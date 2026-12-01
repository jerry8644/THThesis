//! Same public GELU/exp relation in generic-cubic and specialized-tail layouts.
//! Shared endpoint/raw-slope scale; integer coefficient conversion is EXACT.
//! Tails are constrained by disjoint inclusive integer domains in fixed tables.
use ff::Field;
use halo2_proofs::{circuit::{Layouter,SimpleFloorPlanner,Value},dev::MockProver,
 halo2curves::bn256::{Bn256,Fr,G1Affine},
 plonk::{create_proof,keygen_pk,keygen_vk,verify_proof,Advice,Circuit,Column,ConstraintSystem,Error,Expression,Instance,Selector,TableColumn,VerifyingKey},
 poly::{commitment::Params,kzg::{commitment::{KZGCommitmentScheme,ParamsKZG},multiopen::{ProverSHPLONK,VerifierSHPLONK},strategy::SingleStrategy},Rotation},
 transcript::{Blake2bRead,Blake2bWrite,Challenge255,TranscriptReadBuffer,TranscriptWriterBuffer},SerdeFormat};
use num_bigint::BigInt;
use num_integer::Integer;
use num_traits::{ToPrimitive,Zero};
use rand::rngs::OsRng;
use serde::{Deserialize,Serialize};
use serde_json::json;
use std::{fs,path::Path,time::{Instant,Duration},thread,sync::{Arc,atomic::{AtomicBool,Ordering}}};

#[derive(Clone,Deserialize,Serialize)]
struct Cell {kind:i64,left:i64,width:i64,coefficients:Vec<i64>,mode:i64,lo:i64,hi:i64}
#[derive(Clone,Deserialize,Serialize)]struct Input {kind:i64,x:i64,y:i64}
#[derive(Clone,Deserialize)]struct Case {id:String,power:usize,shift:usize,specialized:bool,cells:Vec<Cell>,inputs:Vec<Input>,boundary_inputs:Vec<Input>}
fn field(x:i64)->Fr{if x<0{-Fr::from(x.unsigned_abs())}else{Fr::from(x as u64)}}
fn c(x:i64)->Expression<Fr>{Expression::Constant(field(x))}
fn pow2(n:usize)->Fr{(0..n).fold(Fr::ONE,|x,_|x+x)}
fn bits<const P:usize,const H:usize,const S:bool>()->[usize;6]{
 if S{let b=4*(P+8).div_ceil(4);[b,b,b,4*(4*P-3*H).div_ceil(4),4*(4*P-3*H).div_ceil(4),4*(P+1).div_ceil(4)]}
 else{[32,32,48,4*P+24,4*P+24,48]}
}
fn groups<const P:usize,const H:usize,const S:bool>()->[(usize,usize);6]{let mut at=15;bits::<P,H,S>().map(|b|{let g=(at,b/4);at+=b/4;g})}
fn cols<const P:usize,const H:usize,const S:bool>()->usize{15+bits::<P,H,S>().iter().sum::<usize>()/4}
fn bias<const P:usize,const H:usize,const S:bool>()->i64{1i64<<(bits::<P,H,S>()[2]-1)}
fn limbs(v:&mut[Fr],start:usize,n:usize,x:BigInt){assert!(x>=BigInt::zero()&&x<(BigInt::from(1)<<(4*n)));for i in 0..n{v[start+i]=Fr::from(((&x>>(4*i))&BigInt::from(15)).to_u64().unwrap());}}
fn row<const P:usize,const H:usize,const S:bool>(table:&[Cell],input:&Input)->Vec<Fr>{
 let(j,a)=table.iter().enumerate().find(|(_,a)|a.kind==input.kind&&a.lo<=input.x&&input.x<=a.hi).expect("input outside statement domain");
 let hot=if a.mode==0{1}else{0};let t=if S&&hot==0{0}else{input.x-a.left};let w=BigInt::from(a.width);let tb=BigInt::from(t);
 let den=BigInt::from(1i64<<P)*w.pow(3);
 let num:BigInt=(0..4).map(|i|BigInt::from(a.coefficients[i])*tb.pow(i as u32)*w.pow(3-i as u32)).sum();
 let(yp,rem)=num.div_mod_floor(&den);
 let y=if S&&a.mode==1{0}else if S&&a.mode==2{input.x}else{yp.to_i64().unwrap()};assert_eq!(y,input.y);if a.kind==2{assert!(y>=0);}
 let(remainder,complement)=if S&&hot==0{(BigInt::zero(),BigInt::zero())}else{(rem.clone(),den-1-rem)};
 let mut v=vec![Fr::ZERO;cols::<P,H,S>()];
 for(i,x)in[a.kind,(j+1)as i64,a.left,a.width,a.coefficients[0],a.coefficients[1],a.coefficients[2],a.coefficients[3],a.mode,a.lo,a.hi,input.x,y,t,hot].iter().enumerate(){v[i]=field(*x);}
 for((start,n),x)in groups::<P,H,S>().into_iter().zip([BigInt::from(input.x-a.lo),BigInt::from(a.hi-input.x),BigInt::from(y+bias::<P,H,S>()),remainder,complement,BigInt::from(if a.kind==2{y}else{0})]){limbs(&mut v,start,n,x);}v
}
#[derive(Clone)]struct Joint<const P:usize,const H:usize,const S:bool>{table:Vec<Cell>,rows:Vec<Option<Vec<Fr>>>}
#[derive(Clone,Debug)]struct Config{q:Selector,a:Vec<Column<Advice>>,tab:[Vec<TableColumn>;2],digit:TableColumn,public:[Column<Instance>;3]}
impl<const P:usize,const H:usize,const S:bool>Circuit<Fr> for Joint<P,H,S>{
 type Config=Config;type FloorPlanner=SimpleFloorPlanner;
 fn without_witnesses(&self)->Self{Self{table:self.table.clone(),rows:vec![None;self.rows.len()]}}
 fn configure(m:&mut ConstraintSystem<Fr>)->Config{
  let q=m.complex_selector();let a:Vec<_>=(0..cols::<P,H,S>()).map(|_|m.advice_column()).collect();
  let tab:[Vec<_>;2]=std::array::from_fn(|_|(0..12).map(|_|m.lookup_table_column()).collect());let digit=m.lookup_table_column();
  let public=std::array::from_fn(|_|m.instance_column());for i in [0,11,12]{m.enable_equality(a[i]);}for p in public{m.enable_equality(p);}
  for(kind,table)in[(1,&tab[0]),(2,&tab[1])]{m.lookup("separate function interval table",|m|{let tag=m.query_advice(a[0],Rotation::cur());let active=if kind==1{c(2)-tag}else{tag-c(1)};let q=m.query_selector(q)*active;let mut pairs=vec![(q.clone(),table[0])];for i in 0..11{pairs.push((q.clone()*m.query_advice(a[i],Rotation::cur()),table[i+1]));}pairs});}
  for col in &a[15..]{m.lookup("four bit range digit",|m|vec![(m.query_selector(q)*m.query_advice(*col,Rotation::cur()),digit)]);}
  m.create_gate("same bounded integer function with optional direct tails",|m|{
   let q=m.query_selector(q);let v:Vec<_>=a.iter().map(|col|m.query_advice(*col,Rotation::cur())).collect();
   let g:Vec<_>=groups::<P,H,S>().iter().map(|(start,n)|(0..*n).fold(c(0),|sum,i|sum+v[start+i].clone()*Expression::Constant(pow2(4*i)))).collect();
   let x=v[11].clone();let y=v[12].clone();let t=v[13].clone();let hot=v[14].clone();let mode=v[8].clone();let w=v[3].clone();
   let den=c(1i64<<P)*w.clone()*w.clone()*w.clone();
   let n=v[4].clone()*w.clone()*w.clone()*w.clone()+v[5].clone()*t.clone()*w.clone()*w.clone()+v[6].clone()*t.clone()*t.clone()*w+v[7].clone()*t.clone()*t.clone()*t.clone();
   let mut eq=vec![(v[0].clone()-c(1))*(v[0].clone()-c(2)),g[0].clone()-x.clone()+v[9].clone(),g[1].clone()-v[10].clone()+x.clone(),g[2].clone()-y.clone()-c(bias::<P,H,S>()),c(2)*hot.clone()-(mode.clone()-c(1))*(mode.clone()-c(2)),(v[0].clone()-c(1))*(g[5].clone()-y.clone())];
   if S{eq.extend([t-hot.clone()*(x.clone()-v[2].clone()),g[3].clone()+g[4].clone()-hot.clone()*(den.clone()-c(1)),hot*(n-y.clone()*den-g[3].clone()),mode.clone()*(c(2)-mode.clone())*y.clone(),mode.clone()*(mode-c(1))*(y-x)]);}
   else{eq.extend([t-x+v[2].clone(),g[3].clone()+g[4].clone()-den.clone()+c(1),n-y*den-g[3].clone()]);}
   eq.into_iter().map(|e|q.clone()*e).collect::<Vec<_>>()
  });Config{q,a,tab,digit,public}
 }
 fn synthesize(&self,c:Config,mut l:impl Layouter<Fr>)->Result<(),Error>{
  for(kind,table)in[(1,&c.tab[0]),(2,&c.tab[1])]{l.assign_table(||"independent interval table",|mut t|{for col in table{t.assign_cell(||"disabled",*col,0,||Value::known(Fr::ZERO))?;}let mut j=1;for(i,r)in self.table.iter().enumerate().filter(|(_,r)|r.kind==kind){for(col,v)in table.iter().zip([1,r.kind,(i+1)as i64,r.left,r.width,r.coefficients[0],r.coefficients[1],r.coefficients[2],r.coefficients[3],r.mode,r.lo,r.hi]){t.assign_cell(||"fixed",*col,j,||Value::known(field(v)))?;}j+=1;}Ok(())})?;}
  l.assign_table(||"range 0..15",|mut t|{for i in 0..16{t.assign_cell(||"digit",c.digit,i,||Value::known(Fr::from(i as u64)))?;}Ok(())})?;
  let cells=l.assign_region(||"all input evaluations",|mut r|{let mut cells=Vec::new();for(i,row)in self.rows.iter().enumerate(){c.q.enable(&mut r,i)?;let mut chosen=Vec::new();for j in 0..c.a.len(){let val=row.as_ref().map(|v|Value::known(v[j])).unwrap_or(Value::unknown());let cell=r.assign_advice(||"value",c.a[j],i,||val)?;if [0,11,12].contains(&j){chosen.push(cell.cell());}}cells.push(chosen);}Ok(cells)})?;
  for(i,row)in cells.iter().enumerate(){for j in 0..3{l.constrain_instance(row[j],c.public[j],i)?;}}Ok(())
 }
}
fn instance(rows:&[Input])->Vec<Vec<Fr>>{vec![rows.iter().map(|r|field(r.kind)).collect(),rows.iter().map(|r|field(r.x)).collect(),rows.iter().map(|r|field(r.y)).collect()]}
fn circuit<const P:usize,const H:usize,const S:bool>(case:&Case,rows:&[Input])->Joint<P,H,S>{Joint{table:case.cells.clone(),rows:rows.iter().map(|r|Some(row::<P,H,S>(&case.cells,r))).collect()}}
fn k_for<const P:usize,const H:usize,const S:bool>(c:&Joint<P,H,S>)->u32{(c.table.len().max(c.rows.len()).max(16)+64).next_power_of_two().trailing_zeros()}
fn verify(params:&ParamsKZG<Bn256>,vk:&VerifyingKey<G1Affine>,bytes:&[u8],p:&[Vec<Fr>])->Result<(),Error>{let inst:Vec<_>=p.iter().map(|v|v.as_slice()).collect();let mut reader=Blake2bRead::<_,G1Affine,Challenge255<G1Affine>>::init(bytes);verify_proof::<KZGCommitmentScheme<Bn256>,VerifierSHPLONK<'_,Bn256>,Challenge255<G1Affine>,Blake2bRead<&[u8],G1Affine,Challenge255<G1Affine>>,SingleStrategy<'_,Bn256>>(params,vk,SingleStrategy::new(params),&[inst.as_slice()],&mut reader)}
#[cfg(target_os="macos")]
#[allow(deprecated)]fn rss()->u64{unsafe{let mut i:libc::mach_task_basic_info_data_t=std::mem::zeroed();let mut n=libc::MACH_TASK_BASIC_INFO_COUNT;assert_eq!(libc::task_info(libc::mach_task_self(),libc::MACH_TASK_BASIC_INFO,&mut i as *mut _ as *mut libc::integer_t,&mut n),0);i.resident_size}}
#[cfg(not(target_os="macos"))]fn rss()->u64{let s=fs::read_to_string("/proc/self/status").unwrap();s.lines().find(|s|s.starts_with("VmRSS:")).unwrap().split_whitespace().nth(1).unwrap().parse::<u64>().unwrap()*1024}
fn save(path:impl AsRef<Path>,v:&serde_json::Value){fs::write(path,serde_json::to_vec_pretty(v).unwrap()).unwrap();}
fn validate<const P:usize,const H:usize>(case:&Case){
 assert!([(18,1),(22,2)].contains(&(P,H)));let a=1i64<<P;
 for r in &case.cells{assert!([1,2].contains(&r.kind)&&[0,1,2].contains(&r.mode));assert!(r.width>0&&r.width<256*a);assert!(r.left.unsigned_abs()<=256*a as u64);assert!(r.left<=r.lo&&r.lo<=r.hi&&r.hi<=r.left+r.width);assert!(r.coefficients.len()==4&&r.coefficients.iter().all(|x|x.unsigned_abs()<(1u64<<56)));if r.mode==0{assert_eq!(r.width,a>>H);}if r.mode==1{assert_eq!(r.coefficients,vec![0;4]);}if r.mode==2{assert_eq!(r.kind,1);assert_eq!(r.coefficients,vec![a*r.left,a*r.width,0,0]);}}
 for kind in [1,2]{let rows:Vec<_>=case.cells.iter().filter(|r|r.kind==kind).collect();assert!(!rows.is_empty());for pair in rows.windows(2){assert_eq!(pair[0].hi+1,pair[1].lo);}}
 // x is bounded by disjoint fixed [lo,hi], y biased <2^48, coefficients <2^56,
 // width/offset <2^30, denominators <2^112. Equation absolute difference <2^170 < Fr.
}
fn run<const P:usize,const H:usize,const S:bool>(args:&[String])->Result<(),Box<dyn std::error::Error>>{
 let action=&args[1];let case:Case=serde_json::from_slice(&fs::read(&args[2])?)?;assert_eq!((case.power,case.shift,case.specialized),(P,H,S));validate::<P,H>(&case);
 let out=Path::new(&args[3]);let params_path=Path::new(&args[4]);
 if action=="verify"{let p:Vec<Input>=serde_json::from_slice(&fs::read(out.join("public.json"))?)?;let params=ParamsKZG::<Bn256>::read_custom(&mut fs::File::open(params_path)?,SerdeFormat::Processed)?;let vk=VerifyingKey::<G1Affine>::read::<_,Joint<P,H,S>>(&mut fs::File::open(out.join("vk.bin"))?,SerdeFormat::Processed)?;for trial in 0..2{verify(&params,&vk,&fs::read(out.join(format!("trial_{trial}.proof")))?,&instance(&p))?;}save(out.join("independent_verification.json"),&json!({"passed":true,"proofs":2,"witness_used":false}));return Ok(());}
 let circ=circuit::<P,H,S>(&case,&case.inputs);let p=instance(&case.inputs);let k=k_for(&circ);
 if action=="check"{
  fs::create_dir(out)?;MockProver::run(k,&circ,p.clone())?.assert_satisfied();let bc=circuit::<P,H,S>(&case,&case.boundary_inputs);MockProver::run(k_for(&bc),&bc,instance(&case.boundary_inputs))?.assert_satisfied();let mut rejected=Vec::new();
  for kind in [1,2]{for mode in [0,1,2]{let Some(input)=case.boundary_inputs.iter().find(|i|i.kind==kind&&case.cells.iter().any(|r|r.kind==kind&&r.mode==mode&&r.lo<=i.x&&i.x<=r.hi))else{continue;};let tiny=circuit::<P,H,S>(&case,&[input.clone()]);let tp=instance(&[input.clone()]);let tk=k_for(&tiny);
   for(name,col)in[("interval_index",1),("coefficient",4),("mode",8),("lower_bound",9),("upper_bound",10),("input",11),("output",12),("offset",13),("hot_flag",14),("range",15),("remainder",groups::<P,H,S>()[3].0),("remainder_complement",groups::<P,H,S>()[4].0)]{let mut bad=tiny.clone();bad.rows[0].as_mut().unwrap()[col]+=Fr::ONE;assert!(MockProver::run(tk,&bad,tp.clone())?.verify().is_err(),"accepted {name} mode {mode}");rejected.push(format!("kind{kind}_mode{mode}_{name}"));}
   // Change both public and witness y: it must fail the relation, not merely binding.
   let mut bad=tiny.clone();bad.rows[0].as_mut().unwrap()[12]+=Fr::ONE;let mut pp=tp.clone();pp[2][0]+=Fr::ONE;let g=groups::<P,H,S>();bad.rows[0].as_mut().unwrap()[g[2].0]+=Fr::ONE;if kind==2{bad.rows[0].as_mut().unwrap()[g[5].0]+=Fr::ONE;}assert!(MockProver::run(tk,&bad,pp)?.verify().is_err());rejected.push(format!("kind{kind}_mode{mode}_forged_output"));
   let mut bad=tiny.clone();let v=bad.rows[0].as_mut().unwrap();v[15]+=Fr::from(16);v[16]-=Fr::ONE;assert!(MockProver::run(tk,&bad,tp.clone())?.verify().is_err());rejected.push(format!("kind{kind}_mode{mode}_illegal_digit"));
  }}
  // Force a valid tail descriptor onto the first hot input. Recompute the distance
  // as field arithmetic and alter public y too: signed domain bounds must reject.
  for kind in [1,2]{let tail=case.cells.iter().find(|r|r.kind==kind&&r.mode==1).unwrap();let hot=case.boundary_inputs.iter().find(|i|i.kind==kind&&i.x==tail.hi+1).unwrap();let mut seed=hot.clone();seed.x=tail.hi;seed.y=0;let mut bad=circuit::<P,H,S>(&case,&[seed.clone()]);let v=bad.rows[0].as_mut().unwrap();v[11]=field(hot.x);if !S{v[13]=field(hot.x-tail.left);}v[groups::<P,H,S>()[0].0]+=Fr::ONE;v[groups::<P,H,S>()[1].0]-=Fr::ONE;seed.x=hot.x;assert!(MockProver::run(k_for(&bad),&bad,instance(&[seed]))?.verify().is_err());rejected.push(format!("kind{kind}_hot_input_forged_as_zero_tail"));}
  let mut cs=ConstraintSystem::<Fr>::default();Joint::<P,H,S>::configure(&mut cs);save(out.join("checks.json"),&json!({"passed":true,"k":k,"advice_columns":cs.num_advice_columns(),"lookup_arguments":cs.lookups().len(),"degree":cs.degree(),"boundaries":case.boundary_inputs.len(),"tampering_rejected":rejected,"integer_equation_bound":"<2^170 < Fr modulus","range_table_rows":16}));println!("{} checks passed",case.id);return Ok(());
 }
 assert_eq!(action,"bench");MockProver::run(k,&circ,p.clone())?.assert_satisfied();fs::create_dir(out)?;
 let params=ParamsKZG::<Bn256>::read_custom(&mut fs::File::open(params_path)?,SerdeFormat::Processed)?;assert_eq!(params.k(),k);
 let vk=keygen_vk(&params,&circ.without_witnesses())?;let pk=keygen_pk(&params,vk,&circ.without_witnesses())?;pk.get_vk().write(&mut fs::File::create(out.join("vk.bin"))?,SerdeFormat::Processed)?;
 let inst:Vec<_>=p.iter().map(|r|r.as_slice()).collect();let mut trials=Vec::new();
 for trial in 0..2{
  let circuits=[circ.clone()];let mut transcript=Blake2bWrite::<_,G1Affine,Challenge255<G1Affine>>::init(vec![]);let flag=Arc::new(AtomicBool::new(false));let stop=flag.clone();let sampler=thread::spawn(move||{let mut v=Vec::new();while !stop.load(Ordering::Acquire){v.push((Instant::now(),rss()));thread::sleep(Duration::from_millis(1));}v});let before=rss();let start=Instant::now();
  let result=create_proof::<KZGCommitmentScheme<Bn256>,ProverSHPLONK<'_,Bn256>,Challenge255<G1Affine>,_,Blake2bWrite<Vec<u8>,G1Affine,Challenge255<G1Affine>>,_>(&params,&pk,&circuits,&[inst.as_slice()],OsRng,&mut transcript);
  let proof=transcript.finalize();let end=Instant::now();let after=rss();flag.store(true,Ordering::Release);let sampled=sampler.join().unwrap();result?;let seconds=(end-start).as_secs_f64();let mut trace=vec![(0.,before)];trace.extend(sampled.into_iter().filter(|(t,_)|*t>=start&&*t<=end).map(|(t,v)|((t-start).as_secs_f64(),v)));trace.push((seconds,after));let peak=trace.iter().map(|r|r.1).max().unwrap();let max_gap=trace.windows(2).map(|w|w[1].0-w[0].0).fold(0.,f64::max);
  verify(&params,pk.get_vk(),&proof,&p)?;let mut wrong=p.clone();wrong[2][0]+=Fr::ONE;assert!(verify(&params,pk.get_vk(),&proof,&wrong).is_err());let mut corrupt=proof.clone();let last=corrupt.len()-1;corrupt[last]^=1;assert!(verify(&params,pk.get_vk(),&corrupt,&p).is_err());fs::write(out.join(format!("trial_{trial}.proof")),&proof)?;save(out.join(format!("trial_{trial}_rss.json")),&json!(trace));trials.push(json!({"warmup":trial==0,"seconds":seconds,"peak_rss_bytes":peak,"before_rss_bytes":before,"max_sampling_gap_seconds":max_gap,"proof_bytes":proof.len(),"verified":true,"wrong_output_rejected":true,"corrupt_proof_rejected":true}));
 }
 save(out.join("public.json"),&json!(case.inputs));let mut cs=ConstraintSystem::<Fr>::default();Joint::<P,H,S>::configure(&mut cs);
 save(out.join("timing.json"),&json!({"id":case.id,"power":P,"shift":H,"specialized":S,"k":k,"domain_rows":1usize<<k,"inputs":case.inputs.len(),"gelu_table_rows":case.cells.iter().filter(|c|c.kind==1).count(),"exp_table_rows":case.cells.iter().filter(|c|c.kind==2).count(),"independent_coefficient_tables":2,"advice_columns":cs.num_advice_columns(),"fixed_columns":cs.num_fixed_columns(),"instance_columns":cs.num_instance_columns(),"lookup_arguments":cs.lookups().len(),"degree":cs.degree(),"range_group_bits":bits::<P,H,S>(),"params_path":params_path,"trials":trials}));println!("{} timed and verified",case.id);Ok(())
}
fn main()->Result<(),Box<dyn std::error::Error>>{let args:Vec<_>=std::env::args().collect();let case:Case=serde_json::from_slice(&fs::read(&args[2])?)?;match(case.power,case.shift,case.specialized){(18,1,false)=>run::<18,1,false>(&args),(18,1,true)=>run::<18,1,true>(&args),(22,2,false)=>run::<22,2,false>(&args),(22,2,true)=>run::<22,2,true>(&args),_=>panic!("unsupported fixed setup")}}
