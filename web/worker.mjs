// Runs Esper in a worker, so that a search does not hold up the page:
//
//     const esper = new Worker("worker.mjs", { type: "module" });
//     esper.onmessage = ({ data }) => console.log(data);       // lines the engine prints
//     esper.postMessage({ wasm: "esper.wasm", network: "esper.esprnet" });
//     esper.postMessage("position startpos moves e2e4");
//     esper.postMessage("go movetime 500");
//
// The first message names the module and the network file to fetch; every later
// message is a UCI command line. Commands sent while the engine is still loading,
// or searching, are carried out in order afterwards. Since a search cannot be
// interrupted, `stop` only takes effect once it is over: limit each `go` instead.
import { createEngine } from "./esper.mjs";

let ready = null;

onmessage = ({ data }) => {
  if (typeof data === "string") {
    if (!ready) {
      postMessage("info string send { wasm, network } before any command");
      return;
    }
    ready = ready.then((engine) => {
      engine?.command(data);
      return engine;
    });
    return;
  }
  ready = (async () => {
    try {
      const engine = await createEngine(fetch(data.wasm), (line) => postMessage(line));
      const reply = await fetch(data.network);
      if (!reply.ok) throw new Error(`${data.network}: ${reply.status}`);
      return engine.network(new Uint8Array(await reply.arrayBuffer())) ? engine : null;
    } catch (err) {
      postMessage(`info string could not start the engine: ${err.message}`);
      return null;
    }
  })();
};
