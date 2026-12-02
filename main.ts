import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

// State (b,p): b blocks placed, p cells consumed. A block edge also
// consumes its following separator. Each placement has exactly one path.
export function lineSolve(cells, clue) {
  const n=cells.length, k=clue.length, stride=n+1;
  const low=new Int16Array(k+1),high=new Int16Array(k+1);high[k]=n;
  for(let b=1;b<=k;b++)low[b]=low[b-1]+clue[b-1]+1;
  if(k)low[k]--;
  for(let b=k-1;b>=0;b--)high[b]=high[b+1]-clue[b]-(b<k-1?1:0);
  if(high[0]<0)return null;
  const size=(k+1)*stride;
  const f=new Float64Array(size), back=new Float64Array(size);
  const holes=new Int16Array(stride);
  for(let p=0;p<n;p++) holes[p+1]=holes[p]+(cells[p]===-1?1:0);
  const ends=new Int16Array(k*stride); ends.fill(-1);
  for(let b=0;b<k;b++) for(let p=low[b];p<=high[b];p++) {
    const e=p+clue[b];
    if(holes[e]===holes[p]&&(e===n||cells[e]!==1)) ends[b*stride+p]=e;
  }
  f[0]=1;
  for(let b=0;b<=k;b++) for(let p=low[b];p<=high[b];p++) {
    const idx=b*stride+p, count=f[idx]; if(!count) continue;
    if(p<n&&cells[p]!==1) f[idx+1]+=count;
    if(b<k) {const e=ends[idx];if(e>=0) f[(b+1)*stride+e+(e<n?1:0)]+=count;}
  }
  const total=f[size-1]; if(!total) return null;
  back[size-1]=1;
  for(let b=k;b>=0;b--) for(let p=high[b];p>=low[b];p--) {
    const idx=b*stride+p;
    if(p<n&&cells[p]!==1) back[idx]+=back[idx+1];
    if(b<k) {const e=ends[idx];if(e>=0) back[idx]+=back[(b+1)*stride+e+(e<n?1:0)];}
  }
  const diff=new Float64Array(n+1), canFill=new Int16Array(n+1), canEmpty=new Uint8Array(n);
  for(let b=0;b<=k;b++) for(let p=low[b];p<=high[b];p++) {
    const idx=b*stride+p;if(!f[idx])continue;
    if(p<n&&cells[p]!==1&&back[idx+1]) canEmpty[p]=1;
    if(b<k) {
      const e=ends[idx];if(e<0)continue;
      const suffix=back[(b+1)*stride+e+(e<n?1:0)];if(!suffix)continue;
      canFill[p]++;canFill[e]--;
      const ways=f[idx]*suffix;diff[p]+=ways;diff[e]-=ways;
      if(e<n)canEmpty[e]=1;
    }
  }
  const forced=new Int8Array(n), probability=new Float64Array(n);
  let active=0,ways=0;
  for(let p=0;p<n;p++) {
    active+=canFill[p];ways+=diff[p];
    forced[p]=active?(canEmpty[p]?0:1):-1;
    probability[p]=Math.max(0,Math.min(1,ways/total));
  }
  return {forced,probability,total};
}

export function solve(w,h,rows,cols) {
  const clues=[...rows,...cols], lines=clues.map((_,l)=>Int32Array.from({length:l<h?w:h},(_,p)=>l<h?l*w+p:p*w+l-h));
  let work=0,nodes=0,probes=0,best=new Int8Array(w*h),bestKnown=0;
  // Large, weakly constrained grids can consume the entire batch's runtime.
  // Keep their search deterministic and bounded; preserve the smaller-grid cap.
  const budget=w*h>=2500?20000000:40000000+w*h*18000;
  const STOP=Symbol('work budget');
  const caches=lines.map(()=>new Map());
  function evaluate(cells,l) {
    work+=cells.length;
    if(work>budget)throw STOP;
    const key=Buffer.from(cells.buffer,cells.byteOffset,cells.byteLength).toString('latin1');
    const cache=caches[l];
    if(cache.has(key))return cache.get(key);
    work+=(cells.length+1)*(clues[l].length+1);
    if(work>budget)throw STOP;
    const result=lineSolve(cells,clues[l]);
    if(cache.size>=512)cache.delete(cache.keys().next().value);
    cache.set(key,result);return result;
  }
  function propagate(grid, dirty) {
    const queue=dirty.slice(),queued=new Uint8Array(w+h),info=new Array(w+h);
    for(const l of queue)queued[l]=1;
    for(let head=0;head<queue.length;head++) {
      const l=queue[head];queued[l]=0;
      const indices=lines[l],cells=new Int8Array(indices.length);
      for(let p=0;p<indices.length;p++)cells[p]=grid[indices[p]];
      const r=evaluate(cells,l);if(!r)return null;
      info[l]=r;
      for(let p=0;p<indices.length;p++) if(r.forced[p]&&!cells[p]) {
        const i=indices[p];grid[i]=r.forced[p];
        const other=l<h?h+i%w:Math.floor(i/w);
        if(!queued[other]){queued[other]=1;queue.push(other);}
      }
    }
    return {grid,info};
  }
  function known(grid) {let k=0;for(const v of grid)if(v)k++;return k;}
  function candidates(state) {
    const {grid}=state,unknown=new Int16Array(w+h);
    // Fresh line counts at a fixed point are also useful for choosing a branch.
    const data=lines.map((indices,l)=> {
      const cells=Int8Array.from(indices,i=>grid[i]);
      for(const v of cells)if(!v)unknown[l]++;
      if(!unknown[l])return null;
      return evaluate(cells,l);
    });
    const out=[];
    for(let i=0;i<grid.length;i++)if(!grid[i]) {
      const y=Math.floor(i/w),x=i%w;
      const a=data[y],b=data[h+x];
      const p=(a.probability[x]+b.probability[y])/2;
      const constraint=1/unknown[y]+1/unknown[h+x];
      const entropy=Math.log(a.total)/unknown[y]+Math.log(b.total)/unknown[h+x];
      out.push({i,score:constraint*4-entropy+Math.abs(p-0.5)*0.2});
    }
    out.sort((a,b)=>b.score-a.score||a.i-b.i);return out;
  }
  function trial(grid,i,value) {
    const child=grid.slice();child[i]=value;
    return propagate(child,[Math.floor(i/w),h+i%w]);
  }
  function dfs(state,depth) {
    nodes++;
    while(true) {
      const count=known(state.grid);
      if(count>bestKnown){bestKnown=count;best=state.grid.slice();}
      if(count===w*h)return state.grid;
      const choices=candidates(state);
      let chosen=null,quality=-1,restart=false;
      const limit=Math.min(choices.length,depth<2?choices.length:64);
      for(let c=0;c<limit;c++) {
        const i=choices[c].i;
        probes+=2;
        const filled=trial(state.grid,i,1),empty=trial(state.grid,i,-1);
        if(!filled&&!empty)return null;
        if(!filled||!empty) {state=filled||empty;restart=true;break;}
        const gain1=known(filled.grid)-count,gain2=known(empty.grid)-count;
        const q=(gain1+1)*(gain2+1);
        if(q>quality){quality=q;chosen={i,filled,empty};}
        // Consequences shared by both guesses are unconditional.
        const merged=state.grid.slice(),dirty=[];
        for(let j=0;j<merged.length;j++)if(!merged[j]&&filled.grid[j]&&filled.grid[j]===empty.grid[j]) {
          merged[j]=filled.grid[j];dirty.push(Math.floor(j/w),h+j%w);
        }
        if(dirty.length){state=propagate(merged,[...new Set(dirty)]);if(!state)return null;restart=true;break;}
      }
      if(restart)continue;
      const answer=dfs(chosen.filled,depth+1);
      if(answer)return answer;
      return dfs(chosen.empty,depth+1);
    }
  }
  let answer=null;
  try {
    const root=propagate(new Int8Array(w*h),Array.from({length:w+h},(_,i)=>i));
    if(root)answer=dfs(root,0);
  }catch(e){if(e!==STOP)throw e;}
  const grid=answer||best;
  const solved=!!answer&&verify(grid,w,h,rows,cols);
  return {grid,solved,work,nodes,probes};
}

function runs(cells) {
  const result=[];let count=0;
  for(const v of cells) {if(v===1)count++;else if(count){result.push(count);count=0;}}
  if(count)result.push(count);return result;
}
function verify(grid,w,h,rows,cols) {
  if(grid.some(v=>v!==1&&v!==-1))return false;
  for(let y=0;y<h;y++)if(runs(grid.slice(y*w,(y+1)*w)).join(',')!==rows[y].join(','))return false;
  for(let x=0;x<w;x++)if(runs(Array.from({length:h},(_,y)=>grid[y*w+x])).join(',')!==cols[x].join(','))return false;
  return true;
}

if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href) {
  const input=process.env.MAKEFUN_INPUT_DIR??'/input',output=process.env.MAKEFUN_OUTPUT_DIR??'/output';
  for(const id of readdirSync(input).sort()) {
    const text=readFileSync(join(input,id,'puzzle.txt'),'utf8').trim().split(/\r?\n/);
    const [w,h]=text[0].split(' ').map(Number);
    const clues=text.slice(1).map(l=>l==='0'?[]:l.split(' ').map(Number));
    const r=solve(w,h,clues.slice(0,h),clues.slice(h,h+w));
    const out=Array.from({length:h},(_,y)=>Array.from(r.grid.slice(y*w,(y+1)*w),v=>v===1?'#':'.').join('')).join('\n')+'\n';
    mkdirSync(join(output,id),{recursive:true});writeFileSync(join(output,id,'solution.txt'),out);
    console.error(`${id} ${w}x${h} solved=${r.solved} work=${r.work} nodes=${r.nodes} probes=${r.probes}`);
  }
}
