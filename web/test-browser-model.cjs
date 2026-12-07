const fs = require("node:fs");
const assert = require("node:assert/strict");
const {score} = require("./browser-model.js");
const path = process.argv[2];
const model = JSON.parse(fs.readFileSync(path+"/browser-model.json"));
const cases = JSON.parse(fs.readFileSync(path+"/parity.json"));
let maxP=0,maxC=0;
for(const c of cases){
  const out=score(model,c.features);
  maxP=Math.max(maxP,Math.abs(out.probability-c.probability));
  for(let i=0;i<c.contributions.length;i++)maxC=Math.max(maxC,Math.abs(out.contributions[i]-c.contributions[i]));
}
console.log({cases:cases.length,maxProbabilityError:maxP,maxContributionError:maxC});
assert(maxP<1e-5, "native XGBoost probability parity failed");
assert(maxC<2e-3, "native XGBoost TreeSHAP parity failed");
