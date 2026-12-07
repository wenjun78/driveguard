/* Browser execution of the exact exported XGBoost tree ensemble, with path-dependent TreeSHAP.
 * No model API, secrets, Python server or network calls during prediction. */
(function (root) {
  "use strict";
  function matrix(spec, f) {
    const model = String(f.model ?? "UNKNOWN");
    return [...spec.numeric.map(k => f[k] == null || f[k] === "" ? NaN : Math.fround(Number(f[k]))),
      Math.fround(spec.model_vocab[model] ?? -1), Math.fround(spec.model_freq[model] ?? 0)];
  }
  function healthy(spec, given, model) {
    const h = given.smart_9_raw ?? 20000, t = given.smart_194_raw ?? 30, days = h / 24;
    const workload = {smart_4_raw:20, smart_12_raw:20, smart_192_raw:10, smart_193_raw:Math.max(100,4*days), smart_240_raw:.9*h, smart_241_raw:2e7*days, smart_242_raw:3e7*days};
    const base = {};
    for (const c of spec.numeric) {
      let v=0;
      if(c.endsWith("_normalized")) v=c.startsWith("smart_194_")?100-t:100;
      else if(c.startsWith("smart_194_")) v=t;
      else if(c==="smart_9_raw") v=h;
      else if(c==="smart_9_delta_7d") v=24*7;
      else if(c==="smart_9_delta_30d") v=24*30;
      else if(Object.hasOwn(workload,c)) v=workload[c];
      else if(/^smart_(193|240|241|242)_delta_/.test(c)) v=workload[c.split("_delta_")[0]+"_raw"]/Math.max(1,days)*(c.endsWith("_7d")?7:30);
      else if(c==="capacity_tb") v=given.capacity_tb??12;
      else if(c==="gap_since_prev_obs") v=1;
      if(Object.hasOwn(given,c)&&Number.isFinite(Number(given[c])))v=Number(given[c]);
      base[c]=v;
    }
    return {...base,model:model||"UNKNOWN"};
  }
  function score(model, features) {
    const x=matrix(model.spec,features), names=[...model.spec.numeric,"model_code","model_freq"];
    let margin=Math.log(model.base/(1-model.base));
    const contributions=new Float64Array(x.length);
    for(const [left,right,idx,threshold,missing,cover] of model.trees) {
      const next=(n)=>Number.isNaN(x[idx[n]])?(missing[n]?left[n]:right[n]):x[idx[n]]<Math.fround(threshold[n])?left[n]:right[n];
      let n=0;
      while(left[n]!==-1)n=next(n);
      margin+=Math.fround(threshold[n]);
      // For each leaf the game is a product of per-feature path probabilities.
      // Enumerate cardinality via polynomial coefficients; repeated splits multiply the same feature.
      const visit=(node,path)=>{
        if(left[node]===-1){
          const entries=Array.from(path.entries()), m=entries.length;
          if(!m)return;
          for(let i=0;i<m;i++){
            const [feature,[z,o]]=entries[i];
            if(z===o)continue;
            let poly=[1];
            for(let j=0;j<m;j++)if(i!==j){
              const [a,b]=entries[j][1], p=new Array(poly.length+1).fill(0);
              for(let k=0;k<poly.length;k++){p[k]+=poly[k]*a;p[k+1]+=poly[k]*b;}
              poly=p;
            }
            let weight=1/m, value=0;
            for(let k=0;k<m;k++){value+=poly[k]*weight;if(k+1<m)weight*= (k+1)/(m-1-k);}
            contributions[feature]+=Math.fround(threshold[node])*(o-z)*value;
          }
          return;
        }
        const feature=idx[node], hot=next(node), prior=path.get(feature)||[1,1];
        for(const child of [left[node],right[node]]){
          const p=new Map(path);
          p.set(feature,[prior[0]*(cover[node]>0?cover[child]/cover[node]:0),prior[1]*(child===hot?1:0)]);
          visit(child,p);
        }
      };
      visit(0,new Map());
    }
    const probability=1/(1+Math.exp(-margin));
    const reasons=Array.from(contributions, (v,i)=>({v,i})).sort((a,b)=>b.v-a.v).filter(x=>x.v>0).slice(0,4).map(({i})=>names[i]+"="+(Number.isNaN(x[i])?"nan":Number(x[i].toPrecision(4)).toString()));
    return {probability,contributions:Array.from(contributions),reasons};
  }
  const api={score,healthy};
  if(typeof module!=="undefined"&&module.exports)module.exports=api;
  root.DriveGuardModel=api;
})(globalThis);
