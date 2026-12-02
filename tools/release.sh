#!/usr/bin/env bash
# Bumps Esper's version and starts a GitHub release.
#
#   tools/release.sh patch        # 0.1.0 -> 0.1.1
#   tools/release.sh minor        # 0.1.0 -> 0.2.0
#   tools/release.sh major        # 0.1.0 -> 1.0.0
#   tools/release.sh 0.3.0-rc1    # an explicit version (a hyphen makes it a pre-release)
#   tools/release.sh current      # release the version already in Cargo.toml, no bump
#
#   -n, --dry-run   show what would happen and change nothing
#   -y, --yes       do not ask before pushing
#
# It sets the version in Cargo.toml and Cargo.lock, commits that as
# "release vX.Y.Z", tags the commit vX.Y.Z and pushes the branch and the tag.
# The tag push starts .github/workflows/release.yml, which builds the binaries
# and publishes the GitHub Release; this script does not build anything itself.
#
# It refuses to run unless the branch is main, tracked files have no uncommitted
# changes, main is level with origin/main and the tag does not exist yet.
# Nothing is pushed until you confirm, and a declined or failed run before the
# push leaves only a local commit and tag, which it tells you how to undo.
set -euo pipefail
cd "$(dirname "$0")/.."

branch=main
remote=origin
dry=0
yes=0
bump=""
for arg in "$@"; do
    case "$arg" in
        -n|--dry-run) dry=1 ;;
        -y|--yes) yes=1 ;;
        -h|--help) sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
        -*) echo "error: unknown option $arg" >&2; exit 2 ;;
        *)
            if [ -n "$bump" ]; then echo "error: more than one version argument" >&2; exit 2; fi
            bump=$arg ;;
    esac
done
if [ -z "$bump" ]; then
    echo "usage: tools/release.sh patch|minor|major|current|X.Y.Z [--dry-run] [--yes]" >&2
    exit 2
fi
fail() { echo "error: $*" >&2; exit 1; }

# The first `version = "..."` line of Cargo.toml is the package's own.
old=$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -n 1)
[ -n "$old" ] || fail "cannot read the version from Cargo.toml"

core=${old%%-*}
IFS=. read -r major minor patch <<EOF
$core
EOF
case "$bump" in
    major) new="$((major + 1)).0.0" ;;
    minor) new="$major.$((minor + 1)).0" ;;
    patch) new="$major.$minor.$((patch + 1))" ;;
    current) new=$old ;;
    *)
        new=${bump#v}
        echo "$new" | grep -Eq '^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.]+)?$' \
            || fail "'$bump' is not patch, minor, major, current or a version like 1.2.3"
        [ "$new" != "$old" ] || fail "the version is already $old; use 'current' to release it as it is"
        ;;
esac
tag="v$new"

# Checks, before anything is changed.
[ "$(git rev-parse --abbrev-ref HEAD)" = "$branch" ] || fail "not on $branch"
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    git status --short --untracked-files=no >&2
    fail "tracked files have uncommitted changes; commit them first (a release is built from what is pushed)"
fi
git fetch --quiet --tags "$remote" "$branch"
if git rev-parse -q --verify "refs/tags/$tag" > /dev/null; then fail "tag $tag already exists"; fi
behind=$(git rev-list --count "HEAD..$remote/$branch")
[ "$behind" = 0 ] || fail "$branch is $behind commit(s) behind $remote/$branch; pull first"
ahead=$(git rev-list --count "$remote/$branch..HEAD")
[ -f .github/workflows/release.yml ] || fail ".github/workflows/release.yml is missing; nothing would build the release"

echo "version:  $old -> $new"
echo "tag:      $tag"
if [ "$ahead" != 0 ]; then
    echo "also pushes $ahead local commit(s) not yet on $remote/$branch:"
    git log --oneline "$remote/$branch..HEAD" | sed 's/^/    /'
fi
if [ "$dry" = 1 ]; then
    echo "dry run: nothing changed"
    exit 0
fi

start=$(git rev-parse HEAD)
if [ "$new" != "$old" ]; then
    # Cargo.toml: the first version line only. Cargo.lock: the esper package's entry.
    NEW=$new perl -0pi -e 's/^version = "[^"]*"/version = "$ENV{NEW}"/m' Cargo.toml
    NEW=$new perl -0pi -e 's/(name = "esper"\nversion = ")[^"]*/$1$ENV{NEW}/' Cargo.lock
    grep -q "^version = \"$new\"" Cargo.toml || fail "Cargo.toml was not updated"
    grep -A1 '^name = "esper"$' Cargo.lock | grep -q "^version = \"$new\"" || fail "Cargo.lock was not updated"
    git add Cargo.toml Cargo.lock
    git commit --quiet -m "release $tag"
fi
git tag -a "$tag" -m "Esper $tag"

undo() {
    echo "Nothing was pushed. To undo the local changes:"
    echo "    git tag -d $tag"
    if [ "$new" != "$old" ]; then echo "    git reset --hard $start"; fi
}

if [ "$yes" != 1 ]; then
    printf "Push %s and %s to %s? This publishes the release. [y/N] " "$branch" "$tag" "$remote"
    read -r answer || answer=""
    case "$answer" in
        y|Y|yes) ;;
        *) undo; exit 1 ;;
    esac
fi

# --atomic: the branch and the tag are pushed together or not at all.
if ! git push --atomic "$remote" "$branch" "refs/tags/$tag"; then
    echo "error: the push failed" >&2
    undo
    exit 1
fi

url=$(git remote get-url "$remote" | sed -e 's#^git@github.com:#https://github.com/#' -e 's#\.git$##')
echo
echo "Pushed $tag. The Release workflow is now building the binaries:"
echo "    $url/actions/workflows/release.yml"
echo "When it finishes, the release appears at:"
echo "    $url/releases/tag/$tag"
if command -v gh > /dev/null; then
    echo "To follow the build from here:  gh run watch"
fi
