//! Precision-dependent endpoint/slope Hermite, exact integer semantics.
//! Full [-64,64] table. Public integer inputs/outputs; no float32 casts in circuit.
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
struct Cell {left:i64,vl:i64,vr:i64,ml:i64,mr:i64}
#[derive(Clone,Deserialize,Serialize)]
struct Input {x:i64,y:i64}
#[derive(Clone,Deserialize)]
struct Case {id:String,power:usize,shift:usize,cells:Vec<Cell>,inputs:Vec<Input>,boundaries:Vec<Input>}
fn field(x:i64)->Fr {if x<0{-Fr::from(x.unsigned_abs())}else{Fr::from(x as u64)}}
fn c(x:i64)->Expression<Fr>{Expression::Constant(field(x))}
fn pow2(n:usize)->Fr{(0..n).fold(Fr::ONE,|x,_|x+x)}
fn groups<const P:usize,const H:usize>()->[(usize,usize);4]{
 let mut offset=9;
 [(P-H+1).div_ceil(4),(P-H+1).div_ceil(4),(P+8).div_ceil(4),P-H].map(|n|{let g=(offset,n);offset+=n;g})
}
fn cols<const P:usize,const H:usize>()->usize{let g=groups::<P,H>();g[3].0+g[3].1}
fn bias<const P:usize>()->i64{1i64<<(4*(P+8).div_ceil(4)-1)}
fn digits(v:&mut [Fr],start:usize,n:usize,x:BigInt){
 assert!(x>=BigInt::zero() && x<(BigInt::from(1)<<4*n));
 for i in 0..n{v[start+i]=Fr::from(((&x>>(4*i))&BigInt::from(15)).to_u64().unwrap());}
}
fn make_row<const P:usize,const H:usize>(cells:&[Cell],input:&Input)->Vec<Fr>{
 let a=1i64<<P;let s=1i64<<(P-H);
 assert!((-64*a..=64*a).contains(&input.x));
 let index=(((input.x+64*a)/s)as usize).min(cells.len()-1);
 let cell=&cells[index];let d=input.x-cell.left;assert!((0..=s).contains(&d));
 let t=BigInt::from(d);let w=BigInt::from(s);let w2=w.pow(2);let w3=w.pow(3);let w4=w.pow(4);
 let t2=t.pow(2);let t3=t.pow(3);
 let n:BigInt=BigInt::from(cell.vl)*&w*(2*&t3-3*&t2*&w+&w3)
     +BigInt::from(cell.vr)*&w*(-2*&t3+3*&t2*&w)
     +BigInt::from(cell.ml)*(&t3-2*&t2*&w+&t*&w2)
     +BigInt::from(cell.mr)*(&t3-&t2*&w);
 let (y,r)=n.div_mod_floor(&w4);assert_eq!(y.to_i64().unwrap(),input.y);
 let mut v=vec![Fr::ZERO;cols::<P,H>()];
 for (j,x) in [(index+1)as i64,cell.left,cell.vl,cell.vr,cell.ml,cell.mr,input.x,input.y,d].iter().enumerate(){v[j]=field(*x);}
 for ((start,count),value) in groups::<P,H>().into_iter().zip([BigInt::from(d),BigInt::from(s-d),BigInt::from(input.y+bias::<P>()),r]){digits(&mut v,start,count,value);}
 v
}
#[derive(Clone)]struct Hermite<const P:usize,const H:usize>{table:Vec<Cell>,rows:Vec<Option<Vec<Fr>>>}
#[derive(Clone,Debug)]struct Config{q:Selector,a:Vec<Column<Advice>>,tab:Vec<TableColumn>,digit:TableColumn,public:[Column<Instance>;2]}
impl<const P:usize,const H:usize>Circuit<Fr> for Hermite<P,H>{
 type Config=Config;type FloorPlanner=SimpleFloorPlanner;
 fn without_witnesses(&self)->Self{Self{table:self.table.clone(),rows:vec![None;self.rows.len()]}}
 fn configure(m:&mut ConstraintSystem<Fr>)->Config{
  let q=m.complex_selector();let a:Vec<_>=(0..cols::<P,H>()).map(|_|m.advice_column()).collect();
  let tab:Vec<_>=(0..7).map(|_|m.lookup_table_column()).collect();let digit=m.lookup_table_column();
  let public=std::array::from_fn(|_|m.instance_column());
  for j in [6,7]{m.enable_equality(a[j]);}for p in public{m.enable_equality(p);}
  m.lookup("complete endpoint and slope row",|m|{let q=m.query_selector(q);let mut pairs=vec![(q.clone(),tab[0])];for j in 0..6{pairs.push((q.clone()*m.query_advice(a[j],Rotation::cur()),tab[j+1]));}pairs});
  for col in &a[9..]{m.lookup("direct four-bit digit",|m|vec![(m.query_selector(q)*m.query_advice(*col,Rotation::cur()),digit)]);}
  m.create_gate("bounded exact Hermite integer equation",|m|{
   let q=m.query_selector(q);let v:Vec<_>=a.iter().map(|col|m.query_advice(*col,Rotation::cur())).collect();
   let g:Vec<_>=groups::<P,H>().into_iter().map(|(start,n)|(0..n).fold(c(0),|sum,i|sum+v[start+i].clone()*Expression::Constant(pow2(4*i)))).collect();
   let s=c(1i64<<(P-H));let s2=s.clone()*s.clone();let s3=s2.clone()*s.clone();let t=v[8].clone();let t2=t.clone()*t.clone();let t3=t2.clone()*t.clone();
   let n=v[2].clone()*s.clone()*(c(2)*t3.clone()-c(3)*t2.clone()*s.clone()+s3.clone())
       +v[3].clone()*s.clone()*(-c(2)*t3.clone()+c(3)*t2.clone()*s.clone())
       +v[4].clone()*(t3.clone()-c(2)*t2.clone()*s.clone()+t.clone()*s2)
       +v[5].clone()*(t3-t2*s.clone());
   vec![v[6].clone()-v[1].clone()-t.clone(),g[0].clone()-t.clone(),g[1].clone()+t-s.clone(),g[2].clone()-v[7].clone()-c(bias::<P>()),n-v[7].clone()*s3*s-g[3].clone()].into_iter().map(|v|q.clone()*v).collect::<Vec<_>>()
  });Config{q,a,tab,digit,public}
 }
 fn synthesize(&self,c:Config,mut l:impl Layouter<Fr>)->Result<(),Error>{
  l.assign_table(||"Hermite coefficients",|mut t|{
   for col in &c.tab{t.assign_cell(||"disabled",*col,0,||Value::known(Fr::ZERO))?;}
   for (i,r) in self.table.iter().enumerate(){for (col,v) in c.tab.iter().zip([1,(i+1)as i64,r.left,r.vl,r.vr,r.ml,r.mr]){t.assign_cell(||"fixed tuple",*col,i+1,||Value::known(field(v)))?;}}Ok(())
  })?;
  l.assign_table(||"range 0..15",|mut t|{for i in 0..16{t.assign_cell(||"digit",c.digit,i,||Value::known(Fr::from(i as u64)))?;}Ok(())})?;
  let cells=l.assign_region(||"operations",|mut r|{let mut cells=Vec::new();for (i,row) in self.rows.iter().enumerate(){c.q.enable(&mut r,i)?;let mut public=Vec::new();for j in 0..c.a.len(){let val=row.as_ref().map(|v|Value::known(v[j])).unwrap_or(Value::unknown());let cell=r.assign_advice(||"value",c.a[j],i,||val)?;if [6,7].contains(&j){public.push(cell.cell());}}cells.push(public);}Ok(cells)})?;
  for (i,row) in cells.iter().enumerate(){for j in 0..2{l.constrain_instance(row[j],c.public[j],i)?;}}Ok(())
 }
}
fn public(rows:&[Input])->Vec<Vec<Fr>>{vec![rows.iter().map(|r|field(r.x)).collect(),rows.iter().map(|r|field(r.y)).collect()]}
fn circuit<const P:usize,const H:usize>(case:&Case,rows:&[Input])->Hermite<P,H>{Hermite{table:case.cells.clone(),rows:rows.iter().map(|r|Some(make_row::<P,H>(&case.cells,r))).collect()}}
fn k_for<const P:usize,const H:usize>(c:&Hermite<P,H>)->u32{(c.table.len().max(c.rows.len())+64).next_power_of_two().trailing_zeros()}
fn verify(params:&ParamsKZG<Bn256>,vk:&VerifyingKey<G1Affine>,bytes:&[u8],p:&[Vec<Fr>])->Result<(),Error>{
 let inst:Vec<_>=p.iter().map(|v|v.as_slice()).collect();let mut reader=Blake2bRead::<_,G1Affine,Challenge255<G1Affine>>::init(bytes);
 verify_proof::<KZGCommitmentScheme<Bn256>,VerifierSHPLONK<'_,Bn256>,Challenge255<G1Affine>,Blake2bRead<&[u8],G1Affine,Challenge255<G1Affine>>,SingleStrategy<'_,Bn256>>(params,vk,SingleStrategy::new(params),&[inst.as_slice()],&mut reader)
}
#[cfg(target_os="macos")]
#[allow(deprecated)]fn rss()->u64{unsafe{let mut i:libc::mach_task_basic_info_data_t=std::mem::zeroed();let mut n=libc::MACH_TASK_BASIC_INFO_COUNT;assert_eq!(libc::task_info(libc::mach_task_self(),libc::MACH_TASK_BASIC_INFO,&mut i as *mut _ as *mut libc::integer_t,&mut n),0);i.resident_size}}
#[cfg(not(target_os="macos"))]fn rss()->u64{let s=fs::read_to_string("/proc/self/status").unwrap();s.lines().find(|s|s.starts_with("VmRSS:")).unwrap().split_whitespace().nth(1).unwrap().parse::<u64>().unwrap()*1024}
fn save(path:impl AsRef<Path>,v:&serde_json::Value){fs::write(path,serde_json::to_vec_pretty(v).unwrap()).unwrap();}

fn run<const P:usize,const H:usize>(args:&[String])->Result<(),Box<dyn std::error::Error>>{
 let action=&args[1];let case:Case=serde_json::from_slice(&fs::read(&args[2])?)?;let out=Path::new(&args[3]);let params_path=Path::new(&args[4]);
 assert_eq!((case.power,case.shift),(P,H));assert_eq!(case.cells.len(),128<<H);
 let a=1i64<<P;let s=1i64<<(P-H);
 for (j,r) in case.cells.iter().enumerate(){assert_eq!(r.left,-64*a+j as i64*s);assert!(r.vl.unsigned_abs()<=64*a as u64&&r.vr.unsigned_abs()<=64*a as u64);assert!(r.ml.unsigned_abs()<2*s as u64*s as u64&&r.mr.unsigned_abs()<2*s as u64*s as u64);}
 // Given t in [0,s], table bounds, biased output and remainder bounds,
 // the absolute integer equation difference is <2^150, below Fr modulus.
 assert!(P<=25 && H<=2 && P>=14);
 if action=="verify"{
  let p:Vec<Input>=serde_json::from_slice(&fs::read(out.join("public.json"))?)?;
  let params=ParamsKZG::<Bn256>::read_custom(&mut fs::File::open(params_path)?,SerdeFormat::Processed)?;
  let vk=VerifyingKey::<G1Affine>::read::<_,Hermite<P,H>>(&mut fs::File::open(out.join("vk.bin"))?,SerdeFormat::Processed)?;
  for trial in 0..2{verify(&params,&vk,&fs::read(out.join(format!("trial_{trial}.proof")))?,&public(&p))?;}
  save(out.join("independent_verification.json"),&json!({"passed":true,"proofs":2,"witness_used":false}));return Ok(());
 }
 let circ=circuit::<P,H>(&case,&case.inputs);let p=public(&case.inputs);let k=k_for(&circ);
 if action=="check"{
  fs::create_dir(out)?;
  MockProver::run(k,&circ,p.clone())?.assert_satisfied();
  let bc=circuit::<P,H>(&case,&case.boundaries);MockProver::run(k_for(&bc),&bc,public(&case.boundaries))?.assert_satisfied();
  let tiny=circuit::<P,H>(&case,&case.inputs[..1]);let tp=public(&case.inputs[..1]);let tk=k_for(&tiny);let mut rejected=Vec::new();
  for (name,col) in [("index",0),("left",1),("value_left",2),("value_right",3),("slope_left",4),("slope_right",5),("input",6),("output",7),("offset",8),("offset_digit",9),("gap",groups::<P,H>()[1].0),("output_digit",groups::<P,H>()[2].0),("remainder",groups::<P,H>()[3].0)]{
   let mut bad=tiny.clone();bad.rows[0].as_mut().unwrap()[col]+=Fr::ONE;assert!(MockProver::run(tk,&bad,tp.clone())?.verify().is_err(),"accepted {name}");rejected.push(name);
  }
  let mut bad=tiny.clone();bad.rows[0].as_mut().unwrap()[9]=Fr::from(2).invert().unwrap();assert!(MockProver::run(tk,&bad,tp.clone())?.verify().is_err());rejected.push("fractional_digit");
  let mut bad=tiny.clone();let v=bad.rows[0].as_mut().unwrap();v[9]+=Fr::from(16);v[10]-=Fr::ONE;assert!(MockProver::run(tk,&bad,tp.clone())?.verify().is_err());rejected.push("illegal_digit_same_integer");
  // Forge y+1 and remainder-denominator, preserving the field equation;
  // range decomposition must reject the forged negative remainder.
  let mut bad=tiny.clone();bad.rows[0].as_mut().unwrap()[7]+=Fr::ONE;bad.rows[0].as_mut().unwrap()[groups::<P,H>()[3].0]-=pow2(4*(P-H));let mut pp=tp.clone();pp[1][0]+=Fr::ONE;
  assert!(MockProver::run(tk,&bad,pp)?.verify().is_err());rejected.push("wrong_quotient_compensated_remainder");
  if !params_path.exists(){let params=ParamsKZG::<Bn256>::setup(k,OsRng);params.write_custom(&mut fs::File::create(params_path)?,SerdeFormat::Processed)?;}
  let mut cs=ConstraintSystem::<Fr>::default();Hermite::<P,H>::configure(&mut cs);
  save(out.join("checks.json"),&json!({"passed":true,"k":k,"advice_columns":cs.num_advice_columns(),"lookup_arguments":cs.lookups().len(),"degree":cs.degree(),"boundaries":case.boundaries.len(),"tampering_rejected":rejected,"integer_equation_bound":"<2^150 < Fr modulus","range_table_rows":16}));return Ok(());
 }
 assert_eq!(action,"bench");fs::create_dir(out)?;
 let params=ParamsKZG::<Bn256>::read_custom(&mut fs::File::open(params_path)?,SerdeFormat::Processed)?;assert_eq!(params.k(),k);
 let vk=keygen_vk(&params,&circ.without_witnesses())?;let pk=keygen_pk(&params,vk,&circ.without_witnesses())?;
 pk.get_vk().write(&mut fs::File::create(out.join("vk.bin"))?,SerdeFormat::Processed)?;
 let inst:Vec<_>=p.iter().map(|r|r.as_slice()).collect();let mut trials=Vec::new();
 for trial in 0..2{
  let flag=Arc::new(AtomicBool::new(false));let stop=flag.clone();let sampler=thread::spawn(move||{let mut v=Vec::new();while !stop.load(Ordering::Acquire){v.push((Instant::now(),rss()));thread::sleep(Duration::from_millis(1));}v});
  let circuits=[circ.clone()];let mut transcript=Blake2bWrite::<_,G1Affine,Challenge255<G1Affine>>::init(vec![]);let before=rss();let start=Instant::now();
  let result=create_proof::<KZGCommitmentScheme<Bn256>,ProverSHPLONK<'_,Bn256>,Challenge255<G1Affine>,_,Blake2bWrite<Vec<u8>,G1Affine,Challenge255<G1Affine>>,_>(&params,&pk,&circuits,&[inst.as_slice()],OsRng,&mut transcript);
  let proof=transcript.finalize();let end=Instant::now();let after=rss();flag.store(true,Ordering::Release);let sampled=sampler.join().unwrap();result?;
  let seconds=(end-start).as_secs_f64();let mut trace=vec![(0.,before)];trace.extend(sampled.into_iter().filter(|(t,_)|*t>=start&&*t<=end).map(|(t,v)|((t-start).as_secs_f64(),v)));trace.push((seconds,after));
  let peak=trace.iter().map(|r|r.1).max().unwrap();let max_gap=trace.windows(2).map(|w|w[1].0-w[0].0).fold(0.,f64::max);
  verify(&params,pk.get_vk(),&proof,&p)?;let mut wrong=p.clone();wrong[1][0]+=Fr::ONE;assert!(verify(&params,pk.get_vk(),&proof,&wrong).is_err());
  let mut corrupt=proof.clone();let last=corrupt.len()-1;corrupt[last]^=1;assert!(verify(&params,pk.get_vk(),&corrupt,&p).is_err());
  fs::write(out.join(format!("trial_{trial}.proof")),&proof)?;save(out.join(format!("trial_{trial}_rss.json")),&json!(trace));
  trials.push(json!({"warmup":trial==0,"seconds":seconds,"peak_rss_bytes":peak,"before_rss_bytes":before,"max_sampling_gap_seconds":max_gap,"proof_bytes":proof.len(),"verified":true,"corrupt_proof_rejected":true,"wrong_output_rejected":true}));
 }
 save(out.join("public.json"),&json!(case.inputs));let mut cs=ConstraintSystem::<Fr>::default();Hermite::<P,H>::configure(&mut cs);
 save(out.join("timing.json"),&json!({"id":case.id,"power":P,"shift":H,"k":k,"domain_rows":1usize<<k,"inputs":case.inputs.len(),"table_rows":case.cells.len(),"advice_columns":cs.num_advice_columns(),"lookup_arguments":cs.lookups().len(),"degree":cs.degree(),"trials":trials}));println!("{} complete",case.id);Ok(())
}
fn main()->Result<(),Box<dyn std::error::Error>>{
 let args:Vec<_>=std::env::args().collect();let case:Case=serde_json::from_slice(&fs::read(&args[2])?)?;
 match(case.power,case.shift){(14,0)=>run::<14,0>(&args),(15,0)=>run::<15,0>(&args),(16,0)=>run::<16,0>(&args),(17,0)=>run::<17,0>(&args),(18,1)=>run::<18,1>(&args),(19,1)=>run::<19,1>(&args),(20,1)=>run::<20,1>(&args),(21,1)=>run::<21,1>(&args),(22,2)=>run::<22,2>(&args),(23,2)=>run::<23,2>(&args),(24,2)=>run::<24,2>(&args),(25,2)=>run::<25,2>(&args),_=>panic!("unsupported case")}
}
