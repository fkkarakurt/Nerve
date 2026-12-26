// Checks the package as a user gets it: run from a project that installed it.
import assert from "node:assert/strict";
import { load, Ops } from "@fkkarakurt/nerve/discover";
import Nerve from "@fkkarakurt/nerve";

const d = await load();
const { knee, front } = d.fromTable(`a,T
0.387,0.2408
0.723,0.6152
1.000,1.0000
1.524,1.8808
5.204,11.862
9.583,29.457
19.191,84.016
30.070,164.79
39.482,247.94`, { ops: Ops.ALGEBRA });
console.log(knee.equation, knee.r2);
assert(knee.r2 > 0.999 && front.length > 1, "Kepler's third law");

const nerve = await Nerve.load();
let streamed = "";
const text = nerve.generate("Once upon a time", { steps: 40, seed: 1, onToken: t => { streamed += t; } });
console.log(text);
assert(text.length > 60 && text.endsWith(streamed), "text generation");
assert.equal(text, nerve.generate("Once upon a time", { steps: 40, seed: 1 }), "same seed, same text");

const near = nerve.similarity("a puppy on the grass", "a young dog in the park");
const far = nerve.similarity("a puppy on the grass", "the central bank raised interest rates");
console.log("similarity", near.toFixed(2), far.toFixed(2));
assert(near > far + 0.2, "similar sentences score higher");

nerve.teach([
  { text: "schedule a meeting tomorrow", label: "calendar" },
  { text: "i want to eat a hamburger", label: "food" },
  { text: "go for a run in the park", label: "fitness" },
]);
assert.equal(nerve.classify("i want a pizza").label, "food");
nerve.index(["The capital of France is Paris.", "Coffee contains caffeine."]);
assert.equal(nerve.search("what keeps me awake?")[0].text, "Coffee contains caffeine.");
console.log("package ok");
