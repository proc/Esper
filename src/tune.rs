//! Search parameters that can be tuned with SPSA (`tools/spsa.py`).
//!
//! Each one is also a UCI spin option of the same name. They are always
//! accepted by `setoption`, but only listed by `uci` in builds with the `tune`
//! feature, so GUIs normally don't see them.
//!
//! Each kind of network has its own profile of values: `params!` holds the
//! defaults, tuned for Stockfish's network, and `BUCKETED` the values that
//! differ for Esper's own king-bucketed networks (such as the embedded default,
//! `next.esprnet`).
//! Loading a network applies its profile, so a `setoption` of a parameter must
//! come after `EvalFile` to stick.

use std::sync::atomic::{AtomicI32, AtomicU8, Ordering::Relaxed};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Profile {
    /// Networks in Stockfish's format (`EvalFile <stockfish>`).
    Default = 0,
    /// King-bucketed networks (`bucketed.rs`), such as `next.esprnet`.
    Bucketed = 1,
}

impl Profile {
    pub fn name(self) -> &'static str {
        match self {
            Profile::Default => "default",
            Profile::Bucketed => "bucketed",
        }
    }
}

static ACTIVE: AtomicU8 = AtomicU8::new(Profile::Default as u8);

pub fn active() -> Profile {
    if ACTIVE.load(Relaxed) == Profile::Bucketed as u8 {
        Profile::Bucketed
    } else {
        Profile::Default
    }
}

/// Set every parameter to `profile`'s value, dropping any `setoption` changes.
pub fn apply_profile(profile: Profile) {
    ACTIVE.store(profile as u8, Relaxed);
    for p in ALL {
        p.value.store(p.default_for(profile), Relaxed);
    }
}

pub struct Param {
    pub name: &'static str,
    // Kept outside the struct so the struct itself is immutable and the compiler
    // can fold `default` into the search code in normal builds.
    value: &'static AtomicI32,
    pub default: i32,
    pub min: i32,
    pub max: i32,
}

impl Param {
    const fn new(name: &'static str, value: &'static AtomicI32, default: i32, min: i32, max: i32) -> Param {
        Param { name, value, default, min, max }
    }
    /// The current value. Read at run time in every build, since the value
    /// depends on the network (this measured no slower than a constant).
    #[inline(always)]
    pub fn get(&self) -> i32 {
        self.value.load(Relaxed)
    }
    /// This parameter's default under `profile`.
    pub fn default_for(&self, profile: Profile) -> i32 {
        match profile {
            Profile::Default => self.default,
            Profile::Bucketed => BUCKETED
                .iter()
                .find(|(p, _)| core::ptr::eq(*p, self))
                .map_or(self.default, |&(_, v)| v.clamp(self.min, self.max)),
        }
    }
    pub fn set(&self, v: i32) {
        self.value.store(v.clamp(self.min, self.max), Relaxed);
    }
}

macro_rules! params {
    ($($id:ident = $def:expr, $min:expr, $max:expr;)*) => {
        $(#[allow(non_upper_case_globals)] pub static $id: Param = Param::new(stringify!($id), { static V: AtomicI32 = AtomicI32::new($def); &V }, $def, $min, $max);)*
        pub static ALL: &[&Param] = &[$(&$id),*];
    };
}

params! {
    // Quiet move futility (move loop)
    T_FutBase = 154, 50, 300;
    T_FutMult = 111, 50, 200;
    T_FutAboveAlpha = 81, 0, 200;
    // Reverse futility
    T_RfpImproving = 2806, 1000, 4000;
    // Razoring
    T_RazorMargin = 341, 150, 600;
    // Quiescence futility
    T_QsFutBase = 345, 100, 500;
    // Capture futility and exchange pruning (move loop)
    T_CapFutBase = 239, 100, 400;
    T_CapFutMult = 230, 100, 400;
    T_CapSeeMult = 178, 80, 300;
    // Hash-entry ProbCut
    T_SmallProbCut = 416, 200, 700;
    // Singular extensions
    T_SingularMargin = 988, 500, 1400;
    T_DoubleExtMargin = 0, -100, 100;
    T_TripleExtMargin = 77, 0, 200;
    // LMR / LMP / NMP / ProbCut / Quiet pruning
    T_LmrBase = 771, 250, 1200;
    T_LmrImproving = 187, 80, 360;
    T_LmrTtPv = 3200, 1800, 4600;
    T_LmrCutNode = 4133, 2000, 6000;
    T_LmrStatMult = 430, 200, 750;
    T_LmpScale = 1022, 600, 1600;
    T_NmpBase = 373, 180, 650;
    T_ProbCutMargin = 230, 120, 400;
    T_HistPruneMult = 4337, 2000, 7000;
    T_QuietSeeMult = 25, 12, 45;
    // Evaluation / Correction history / Fortress / Time management
    T_FortressRule50 = 30, 16, 60;
    T_CorrPawn = 13423, 6000, 24000;
    T_CorrMinor = 10317, 3000, 18000;
    T_CorrMajor = 8325, 0, 20000;
    T_CorrKp = 7082, 0, 18000;
    T_CorrNonPawn = 12329, 5000, 22000;
    T_CorrCont2 = 8936, 2000, 16000;
    T_TimeFalling = 229, 100, 400;
    T_TimeInstability = 2160, 1000, 3500;
    T_TimeOptScale = 1000, 700, 1300;
    T_TimeMaxScale = 1000, 700, 1300;
}

/// Values for king-bucketed networks where they differ from the defaults above
/// (the default network's profile; `tools/spsa.py` tunes it by default). A parameter not listed
/// keeps its default.
// Intermediate values: SPSA iteration 126 of 500 (48 games each, 8+0.08).
pub static BUCKETED: &[(&Param, i32)] = &[
    (&T_FutBase, 156),
    (&T_FutMult, 109),
    (&T_FutAboveAlpha, 84),
    (&T_RfpImproving, 2790),
    (&T_RazorMargin, 339),
    (&T_QsFutBase, 347),
    (&T_CapFutBase, 237),
    (&T_CapFutMult, 227),
    (&T_CapSeeMult, 186),
    (&T_SmallProbCut, 424),
    (&T_SingularMargin, 942),
    (&T_DoubleExtMargin, -1),
    (&T_TripleExtMargin, 90),
    (&T_LmrBase, 752),
    (&T_LmrImproving, 186),
    (&T_LmrTtPv, 3297),
    (&T_LmrCutNode, 4002),
    (&T_LmrStatMult, 415),
    (&T_LmpScale, 1003),
    (&T_NmpBase, 359),
    (&T_ProbCutMargin, 231),
    (&T_HistPruneMult, 4271),
    (&T_CorrPawn, 13260),
    (&T_CorrMinor, 10117),
    (&T_CorrMajor, 8898),
    (&T_CorrKp, 6934),
    (&T_CorrNonPawn, 12532),
    (&T_CorrCont2, 8736),
    (&T_TimeFalling, 241),
    (&T_TimeInstability, 2301),
    (&T_TimeOptScale, 1044),
    (&T_TimeMaxScale, 1004),
];

/// Set a parameter by its UCI name; returns false if there is none of that name.
pub fn set_by_name(name: &str, value: &str) -> bool {
    match ALL.iter().find(|p| p.name.eq_ignore_ascii_case(name)) {
        Some(p) => {
            if let Ok(v) = value.trim().parse::<i32>() {
                p.set(v);
            }
            true
        }
        None => false,
    }
}

pub fn print_uci_options() {
    if cfg!(feature = "tune") {
        for p in ALL {
            let d = p.default_for(active());
            println!("option name {} type spin default {} min {} max {}", p.name, d, p.min, p.max);
        }
    }
}
