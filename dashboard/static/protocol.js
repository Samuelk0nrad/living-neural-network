// Binary messages from the server, little-endian. Packed by pack_frame and
// pack_topology in dashboard/simulation.py.

const FRAME = 1;
const TOPOLOGY = 2;
const WEIGHTS = 3;

export function decode(buffer) {
  const view = new DataView(buffer);
  const type = view.getUint32(0, true);
  if (type === TOPOLOGY) return decodeTopology(buffer, view);
  if (type === FRAME) return decodeFrame(buffer, view);
  if (type === WEIGHTS) return decodeWeights(buffer, view);
  return null;
}

function decodeFrame(buffer, view) {
  const nSpikes = view.getUint32(24, true);
  const nTrace = view.getUint32(28, true);
  const n = (buffer.byteLength - 32 - 6 * nSpikes - 4 * nTrace) / 4;
  let offset = 32;
  const v = new Float32Array(buffer, offset, n);
  offset += 4 * n;
  const spikeOffsets = new Float32Array(buffer, offset, nSpikes);
  offset += 4 * nSpikes;
  const trace = new Float32Array(buffer, offset, nTrace);
  offset += 4 * nTrace;
  return {
    type: "frame",
    version: view.getUint32(4, true),
    t: view.getFloat64(8, true), // simulated ms after the last step of the batch
    dt: view.getFloat32(16, true),
    nSteps: view.getUint32(20, true),
    v, // membrane potential of every neuron at time t
    spikeOffsets, // spike times relative to t (<= 0), ascending
    spikeIds: new Uint16Array(buffer, offset, nSpikes),
    trace, // potential of the probed neuron after each step of the batch
  };
}

function decodeWeights(buffer, view) {
  const n = view.getUint32(8, true);
  const synapses = view.getUint32(12, true);
  return {
    type: "weights",
    version: view.getUint32(4, true),
    // mean weight of each synapse type, in mV
    means: { ee: view.getFloat32(16, true), ei: view.getFloat32(20, true), ie: view.getFloat32(24, true) },
    // per synapse, in topology order: strength relative to the start (1 = unchanged)
    strength: new Float32Array(buffer, 28, synapses),
    theta: new Float32Array(buffer, 28 + 4 * synapses, n), // each neuron's spike threshold (mV)
  };
}

function decodeTopology(buffer, view) {
  const n = view.getUint32(8, true);
  const pos = new Float32Array(buffer, 12, 3 * n); // unit cube
  const inhibitory = new Uint8Array(buffer, 12 + 12 * n, n);
  const bits = new Uint8Array(buffer, 13 * n + 12);

  // Bit (i * n + j) says neuron j projects onto neuron i. Turn that into
  // per-neuron lists: targets of j are outTargets[outStart[j] .. outStart[j + 1]),
  // sources of i are inSources[inStart[i] .. inStart[i + 1]).
  // outSynapse / inSynapse give each entry's synapse number: its position in
  // bit order, which is also its index into the weights message.
  const outStart = new Uint32Array(n + 1);
  const inStart = new Uint32Array(n + 1);
  const forEachSynapse = (visit) => {
    for (let byte = 0; byte < bits.length; byte++) {
      let b = bits[byte];
      while (b) {
        const bit = 31 - Math.clz32(b & -b);
        b &= b - 1;
        const index = byte * 8 + bit;
        const post = Math.floor(index / n);
        visit(index - post * n, post);
      }
    }
  };
  forEachSynapse((pre, post) => {
    outStart[pre + 1]++;
    inStart[post + 1]++;
  });
  for (let i = 0; i < n; i++) {
    outStart[i + 1] += outStart[i];
    inStart[i + 1] += inStart[i];
  }
  const synapses = outStart[n];
  const outTargets = new Uint16Array(synapses);
  const inSources = new Uint16Array(synapses);
  const outSynapse = new Uint32Array(synapses);
  const inSynapse = new Uint32Array(synapses);
  const outFill = outStart.slice(0, n);
  const inFill = inStart.slice(0, n);
  let synapse = 0;
  forEachSynapse((pre, post) => {
    outSynapse[outFill[pre]] = synapse;
    outTargets[outFill[pre]++] = post;
    inSynapse[inFill[post]] = synapse;
    inSources[inFill[post]++] = pre;
    synapse++;
  });

  // Raster rows: neurons sorted by x position, like the matplotlib raster in main.py.
  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => pos[3 * a] - pos[3 * b]);
  const rank = new Uint16Array(n);
  order.forEach((neuron, row) => (rank[neuron] = row));

  let nInhibitory = 0;
  for (let i = 0; i < n; i++) nInhibitory += inhibitory[i];

  return {
    type: "topology",
    version: view.getUint32(4, true),
    n,
    pos,
    inhibitory,
    nInhibitory,
    synapses,
    outStart,
    outTargets,
    outSynapse,
    inStart,
    inSources,
    inSynapse,
    rank,
    order,
  };
}
