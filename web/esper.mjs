// Esper as a WebAssembly module, for a web page (in a worker: see worker.mjs) or
// for Node. Build the module with
//
//     cargo build --release --target wasm32-unknown-unknown --no-default-features
//
// which writes target/wasm32-unknown-unknown/release/esper.wasm, then
//
//     const engine = await createEngine(wasmBytes, line => console.log(line));
//     engine.network(networkBytes);        // a network file, once, first
//     engine.command("position startpos moves e2e4");
//     engine.command("go movetime 500");   // returns when the search is over
//
// The engine speaks UCI. A search runs inside command() and cannot be stopped,
// so give every `go` a limit: movetime, depth, nodes or clock times.

/**
 * @param {BufferSource | WebAssembly.Module | Response | Promise<Response>} wasm the module
 * @param {(line: string) => void} onLine called with each line the engine prints
 */
export async function createEngine(wasm, onLine) {
  let memory;
  let pending = "";
  const decoder = new TextDecoder();
  const imports = {
    esper: {
      write(ptr, len) {
        // A view made now: the memory moves when it grows.
        pending += decoder.decode(new Uint8Array(memory.buffer, ptr, len));
        const lines = pending.split("\n");
        pending = lines.pop();
        for (const line of lines) onLine(line);
      },
      now: () => performance.now(),
    },
  };
  let instance;
  if (wasm instanceof WebAssembly.Module) {
    instance = await WebAssembly.instantiate(wasm, imports);
  } else if (wasm instanceof ArrayBuffer || ArrayBuffer.isView(wasm)) {
    ({ instance } = await WebAssembly.instantiate(wasm, imports));
  } else {
    ({ instance } = await WebAssembly.instantiateStreaming(wasm, imports));
  }
  const x = instance.exports;
  memory = x.memory;

  // Copy bytes into the module's memory; the caller frees them or hands them over.
  const give = (bytes) => {
    const ptr = x.esper_alloc(bytes.length);
    new Uint8Array(memory.buffer, ptr, bytes.length).set(bytes);
    return ptr;
  };
  const encoder = new TextEncoder();

  return {
    /** Evaluate with this network file (a Uint8Array). False if it is not one. */
    network(bytes) {
      return x.esper_network(give(bytes), bytes.length) === 1;
    },
    /** Run one or more UCI command lines. False once the engine has quit. */
    command(text) {
      const bytes = encoder.encode(text);
      const ptr = give(bytes);
      try {
        return x.esper_command(ptr, bytes.length) === 1;
      } finally {
        x.esper_free(ptr, bytes.length);
      }
    },
  };
}
