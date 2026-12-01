//! GELU and exp in one circuit, each with its own coefficient lookup table.
//! Derived from large_input_table_bench; identical integer arithmetic and memory instrumentation.
//! Fixed tagged row lookup; normalized cubic; bounded radix range checks.
//! Public function/input/output. This does not prove attention or normalization.
use ff::Field;
use halo2_proofs::{
    circuit::{Layouter, SimpleFloorPlanner, Value}, dev::MockProver,
    halo2curves::bn256::{Bn256, Fr, G1Affine},
    plonk::{create_proof,keygen_pk,keygen_vk,verify_proof,Advice,Circuit,Column,ConstraintSystem,Error,Expression,Instance,Selector,TableColumn,VerifyingKey},
    poly::{commitment::Params,kzg::{commitment::{KZGCommitmentScheme,ParamsKZG},multiopen::{ProverSHPLONK,VerifierSHPLONK},strategy::SingleStrategy},Rotation},
    transcript::{Blake2bRead,Blake2bWrite,Challenge255,TranscriptReadBuffer,TranscriptWriterBuffer},SerdeFormat,
};
use num_bigint::BigInt;
use num_integer::Integer;
use num_traits::{ToPrimitive,Zero};
use rand::rngs::OsRng;
use serde::{Deserialize,Serialize};
use serde_json::json;
use std::{fs,path::Path,time::{Instant,Duration},thread,sync::{Arc,atomic::{AtomicBool,Ordering}}};

const BIAS:i64=1<<47;
// A digit uses B bits, where B divides all original integer capacities.
// This changes representation only: 32/32/48/96/96/48-bit bounds stay exact.
fn groups<const B:usize>()->[(usize,usize);6]{
    assert!([1,2,4,8].contains(&B));
    let mut offset=16;
    [32,32,48,96,96,48].map(|bits|{let pair=(offset,bits/B);offset+=bits/B;pair})
}
fn columns<const B:usize>()->usize{16+352/B}
fn assert_table_cap<const B:usize>(cells:&[Cell]){
    for kind in [1,2]{let n=cells.iter().filter(|c|c.kind==kind).count();if n>0{assert!((1usize<<B)<=n,"range table exceeds a function table");}}
}
fn field(x:i64)->Fr {if x<0{-Fr::from(x.unsigned_abs())}else{Fr::from(x as u64)}}
fn constant(x:i64)->Expression<Fr>{Expression::Constant(field(x))}

#[derive(Clone,Deserialize,Serialize)]
struct Cell {kind:i64,left:i64,width:i64,coefficients:Vec<i64>,left_value:i64,right_value:i64}
#[derive(Clone,Deserialize,Serialize)]
struct Input {kind:i64,x:i64,y:i64}
#[derive(Clone,Deserialize,Serialize)]
struct Case {id:String,cells:Vec<Cell>,inputs:Vec<Input>,boundary_inputs:Vec<Input>}
#[derive(Clone)]
struct Joint<const B:usize> {table:Vec<Cell>,rows:Vec<Option<Vec<Fr>>>}
#[derive(Clone,Debug)]
struct Config {q:Selector,a:Vec<Column<Advice>>,tab:[Vec<TableColumn>;2],byte:TableColumn,public:[Column<Instance>;3]}

fn limbs<const B:usize>(values:&mut [Fr],start:usize,count:usize,value:BigInt){
    assert!(value>=BigInt::zero());
    assert!(value<(BigInt::from(1u64)<<(B*count)));
    for i in 0..count{values[start+i]=Fr::from(((&value>>(B*i))&BigInt::from((1u64<<B)-1)).to_u64().unwrap());}
}
fn row<const B:usize>(table:&[Cell],input:&Input)->Vec<Fr>{
    let (j,c)=table.iter().enumerate().find(|(_,c)|c.kind==input.kind && c.left<=input.x && input.x<=c.left+c.width).unwrap();
    let t=input.x-c.left;let w=c.width;
    let l=if t==0{1}else{0};let r=if t==w{1}else{0};let interior=1-l-r;
    let wb=BigInt::from(w);let tb=BigInt::from(t);
    let num:BigInt=(0..4).map(|i|BigInt::from(c.coefficients[i])*tb.pow(i as u32)*wb.pow(3-i as u32)).sum();
    let den=BigInt::from(128)*wb.pow(3);
    let (yp,rem)=num.div_mod_floor(&den);
    let y=if l==1{c.left_value}else if r==1{c.right_value}else{yp.to_i64().unwrap()};
    assert_eq!(y,input.y);
    if c.kind==2{assert!(y>=0);}
    let remainder=if interior==1{rem}else{BigInt::zero()};
    let mut v=vec![Fr::ZERO;columns::<B>()];
    for (i,x) in [c.kind,(j+1)as i64,c.left,w,c.coefficients[0],c.coefficients[1],c.coefficients[2],c.coefficients[3],c.left_value,c.right_value,input.x,y,t,l,r,interior].iter().enumerate(){v[i]=field(*x);}
    let values=[BigInt::from(t-interior),BigInt::from(w-t-interior),
        BigInt::from(y+BIAS),remainder.clone(),den-1-remainder,
        BigInt::from(if c.kind==2{y}else{0})];
    for ((start,count),value) in groups::<B>().into_iter().zip(values){limbs::<B>(&mut v,start,count,value);}
    v
}

impl<const B:usize> Circuit<Fr> for Joint<B> {
    type Config=Config;type FloorPlanner=SimpleFloorPlanner;
    fn without_witnesses(&self)->Self{Self{table:self.table.clone(),rows:vec![None;self.rows.len()]}}
    fn configure(m:&mut ConstraintSystem<Fr>)->Config{
        let q=m.complex_selector();let a:Vec<_>=(0..columns::<B>()).map(|_|m.advice_column()).collect();
        let tab:[Vec<_>;2]=std::array::from_fn(|_|(0..11).map(|_|m.lookup_table_column()).collect());let byte=m.lookup_table_column();
        let public=std::array::from_fn(|_|m.instance_column());
        for i in [0,10,11]{m.enable_equality(a[i]);}for p in public{m.enable_equality(p);}
        for (kind,table) in [(1,&tab[0]),(2,&tab[1])]{
            m.lookup("separate complete coefficient table",|m|{
                let tag=m.query_advice(a[0],Rotation::cur());
                let active=if kind==1{constant(2)-tag}else{tag-constant(1)};
                let s=m.query_selector(q)*active;let mut v=vec![(s.clone(),table[0])];
                for i in 0..10{v.push((s.clone()*m.query_advice(a[i],Rotation::cur()),table[i+1]));}v
            });
        }
        for col in &a[16..]{m.lookup("integer radix digit membership",|m|vec![(m.query_selector(q)*m.query_advice(*col,Rotation::cur()),byte)]);}
        m.create_gate("exact integer polynomial, endpoints and width-dependent ranges",|m|{
            let s=m.query_selector(q);let v:Vec<_>=a.iter().map(|c|m.query_advice(*c,Rotation::cur())).collect();
            let groups:Vec<_>=groups::<B>().iter().map(|(start,n)|{(0..*n).fold(constant(0),|acc,i|acc+v[start+i].clone()*Expression::Constant((0..B*i).fold(Fr::ONE,|z,_|z+z)))}).collect();
            let w=v[3].clone();let t=v[12].clone();let y=v[11].clone();let l=v[13].clone();let r=v[14].clone();let inside=v[15].clone();
            let den=constant(128)*w.clone()*w.clone()*w.clone();
            let polynomial=v[4].clone()*w.clone()*w.clone()*w.clone()+v[5].clone()*t.clone()*w.clone()*w.clone()+v[6].clone()*t.clone()*t.clone()*w.clone()+v[7].clone()*t.clone()*t.clone()*t.clone();
            vec![
                (v[0].clone()-constant(1))*(v[0].clone()-constant(2)),
                v[10].clone()-v[2].clone()-t.clone(),
                l.clone()*(l.clone()-constant(1)),r.clone()*(r.clone()-constant(1)),inside.clone()*(inside.clone()-constant(1)),
                l.clone()+r.clone()+inside.clone()-constant(1),
                l.clone()*t.clone(),r.clone()*(t.clone()-w.clone()),
                groups[0].clone()-t.clone()+inside.clone(),groups[1].clone()-w+t+inside.clone(),
                groups[2].clone()-y.clone()-constant(BIAS),
                groups[3].clone()+groups[4].clone()-den.clone()+constant(1),
                inside*(polynomial-y.clone()*den-groups[3].clone()),
                l*(y.clone()-v[8].clone()),r*(y.clone()-v[9].clone()),
                (v[0].clone()-constant(1))*(groups[5].clone()-y),
            ].into_iter().map(|x|s.clone()*x).collect::<Vec<_>>()
        });
        Config{q,a,tab,byte,public}
    }
    fn synthesize(&self,c:Config,mut layouter:impl Layouter<Fr>)->Result<(),Error>{
        for (kind,table) in [(1,&c.tab[0]),(2,&c.tab[1])]{
            layouter.assign_table(||"separate function coefficients",|mut t|{
                for col in table{t.assign_cell(||"disabled",*col,0,||Value::known(Fr::ZERO))?;}
                let mut table_row=1;
                for (i,r) in self.table.iter().enumerate().filter(|(_,r)|r.kind==kind){
                    let values=[1,r.kind,(i+1)as i64,r.left,r.width,r.coefficients[0],r.coefficients[1],r.coefficients[2],r.coefficients[3],r.left_value,r.right_value];
                    for (col,v) in table.iter().zip(values){t.assign_cell(||"tuple",*col,table_row,||Value::known(field(v)))?;}
                    table_row+=1;
                }Ok(())
            })?;
        }
        layouter.assign_table(||"bounded radix range table",|mut t|{for i in 0..(1usize<<B){t.assign_cell(||"byte",c.byte,i,||Value::known(Fr::from(i as u64)))?;}Ok(())})?;
        let public_cells=layouter.assign_region(||"both functions",|mut reg|{
            let mut public_cells=Vec::new();
            for (i,row) in self.rows.iter().enumerate(){
                c.q.enable(&mut reg,i)?;let mut chosen=Vec::new();
                for j in 0..columns::<B>(){
                    let v=row.as_ref().map(|r|Value::known(r[j])).unwrap_or(Value::unknown());
                    let cell=reg.assign_advice(||"witness",c.a[j],i,||v)?;
                    if [0,10,11].contains(&j){chosen.push(cell.cell());}
                }public_cells.push(chosen);
            }Ok(public_cells)
        })?;
        for (i,row) in public_cells.iter().enumerate(){for j in 0..3{layouter.constrain_instance(row[j],c.public[j],i)?;}}
        Ok(())
    }
}

fn instance(inputs:&[Input])->Vec<Vec<Fr>>{vec![inputs.iter().map(|r|field(r.kind)).collect(),inputs.iter().map(|r|field(r.x)).collect(),inputs.iter().map(|r|field(r.y)).collect()]}
fn k_for<const B:usize>(c:&Joint<B>)->u32{((c.table.iter().filter(|r|r.kind==1).count().max(c.table.iter().filter(|r|r.kind==2).count())).max(c.rows.len()).max(1usize<<B)+64).next_power_of_two().trailing_zeros()}
fn verify(params:&ParamsKZG<Bn256>,vk:&VerifyingKey<G1Affine>,bytes:&[u8],public:&[Vec<Fr>])->Result<(),Error>{
    let instances:Vec<&[Fr]>=public.iter().map(|r|r.as_slice()).collect();
    let mut reader=Blake2bRead::<_,G1Affine,Challenge255<G1Affine>>::init(bytes);
    verify_proof::<KZGCommitmentScheme<Bn256>,VerifierSHPLONK<'_,Bn256>,Challenge255<G1Affine>,Blake2bRead<&[u8],G1Affine,Challenge255<G1Affine>>,SingleStrategy<'_,Bn256>>(params,vk,SingleStrategy::new(params),&[instances.as_slice()],&mut reader)
}

fn correctness_main<const B:usize>()->Result<(),Box<dyn std::error::Error>>{
    let args:Vec<_>=std::env::args().collect();let action=&args[1];let source=Path::new(&args[2]);let out=Path::new(&args[3]);
    if action=="verify"{
        let public:Vec<Input>=serde_json::from_slice(&fs::read(source)?)?;
        let params=ParamsKZG::<Bn256>::read_custom(&mut fs::File::open(out.join("params.bin"))?,SerdeFormat::Processed)?;
        let vk=VerifyingKey::<G1Affine>::read::<_,Joint<B>>(&mut fs::File::open(out.join("vk.bin"))?,SerdeFormat::Processed)?;
        verify(&params,&vk,&fs::read(out.join("joint.proof"))?,&instance(&public))?;
        fs::write(out.join("independent_verification.json"),serde_json::to_vec_pretty(&json!({"passed":true,"loaded_witness":false,"public_operations":public.len()}))?)?;
        println!("independent verification passed");return Ok(());
    }
    let case:Case=serde_json::from_slice(&fs::read(source)?)?;
    assert_table_cap::<B>(&case.cells);
    assert!(!case.cells.is_empty());
    assert!(!case.inputs.is_empty());
    for cell in &case.cells{
        assert!([1,2].contains(&cell.kind)&&cell.width>0&&cell.width<(1<<24));
        assert!(cell.coefficients.len()==4&&cell.coefficients.iter().all(|v|v.unsigned_abs()<(1<<40)));
        assert!(cell.left_value.unsigned_abs()<(1<<47)&&cell.right_value.unsigned_abs()<(1<<47));
    }
    let rows:Vec<_>=case.inputs.iter().map(|r|Some(row::<B>(&case.cells,r))).collect();
    let circuit=Joint::<B>{table:case.cells.clone(),rows};let public=instance(&case.inputs);let k=k_for(&circuit);
    MockProver::run(k,&circuit,public.clone())?.assert_satisfied();
    let boundaries=Joint::<B>{table:case.cells.clone(),rows:case.boundary_inputs.iter().map(|r|Some(row::<B>(&case.cells,r))).collect()};
    MockProver::run(k_for(&boundaries),&boundaries,instance(&case.boundary_inputs))?.assert_satisfied();
    // Mutate actual witness columns, not merely the host-side validator.
    let mut rejected=Vec::new();
    for (name,col) in [("function",0),("table_index",1),("left",2),("width",3),("coefficient",4),("input",10),("output",11),("offset",12),("endpoint_flag",13),("interior_flag",15),("low_limb",16),("width_complement",groups::<B>()[1].0),("remainder",groups::<B>()[3].0),("remainder_complement",groups::<B>()[4].0)]{
        let mut bad=circuit.clone();bad.rows[0].as_mut().unwrap()[col]+=Fr::ONE;
        assert!(MockProver::run(k,&bad,public.clone())?.verify().is_err(),"accepted {name}");rejected.push(name);
    }
    let mut fractional=circuit.clone();fractional.rows[0].as_mut().unwrap()[16]=Fr::from(2).invert().unwrap();
    assert!(MockProver::run(k,&fractional,public.clone())?.verify().is_err());rejected.push("fractional_range_limb");
    // Preserve the reconstructed integer but use an illegal digit.
    // This must fail membership, independently of the arithmetic gates.
    let mut carried=circuit.clone();
    carried.rows[0].as_mut().unwrap()[16]+=Fr::from(1u64<<B);
    carried.rows[0].as_mut().unwrap()[17]-=Fr::ONE;
    assert!(MockProver::run(k,&carried,public.clone())?.verify().is_err());rejected.push("out_of_range_digit_same_integer");
    for kind in [1,2]{
        let index=case.inputs.iter().position(|r|r.kind==kind).expect("both functions required for checks");
        for invalid_tag in [0,3,3-kind]{
            let mut bad=circuit.clone();bad.rows[index].as_mut().unwrap()[0]=field(invalid_tag);
            let mut wrong_public=public.clone();wrong_public[0][index]=field(invalid_tag);
            assert!(MockProver::run(k,&bad,wrong_public)?.verify().is_err(),"accepted invalid function routing");
        }
    }
    fs::create_dir(out)?;
    let params=ParamsKZG::<Bn256>::setup(k,OsRng);
    params.write_custom(&mut fs::File::create(out.join("params.bin"))?,SerdeFormat::Processed)?;
    let vk=keygen_vk(&params,&circuit.without_witnesses())?;
    let pk=keygen_pk(&params,vk,&circuit.without_witnesses())?;
    pk.get_vk().write(&mut fs::File::create(out.join("vk.bin"))?,SerdeFormat::Processed)?;
    let inst:Vec<&[Fr]>=public.iter().map(|r|r.as_slice()).collect();
    let mut transcript=Blake2bWrite::<_,G1Affine,Challenge255<G1Affine>>::init(vec![]);let start=Instant::now();
    create_proof::<KZGCommitmentScheme<Bn256>,ProverSHPLONK<'_,Bn256>,Challenge255<G1Affine>,_,Blake2bWrite<Vec<u8>,G1Affine,Challenge255<G1Affine>>,_>(&params,&pk,&[circuit.clone()],&[inst.as_slice()],OsRng,&mut transcript)?;
    let proof=transcript.finalize();let seconds=start.elapsed().as_secs_f64();verify(&params,pk.get_vk(),&proof,&public)?;
    let mut corrupted=proof.clone();let last=corrupted.len()-1;corrupted[last]^=1;assert!(verify(&params,pk.get_vk(),&corrupted,&public).is_err());
    let mut wrong=public.clone();wrong[2][0]+=Fr::ONE;assert!(verify(&params,pk.get_vk(),&proof,&wrong).is_err());
    let mut changed=circuit.without_witnesses();changed.table[0].coefficients[0]+=1;
    let wrong_vk=keygen_vk(&params,&changed)?;assert!(verify(&params,&wrong_vk,&proof,&public).is_err());
    fs::write(out.join("joint.proof"),&proof)?;
    fs::write(out.join("public.json"),serde_json::to_vec_pretty(&case.inputs)?)?;
    fs::write(out.join("verification.json"),serde_json::to_vec_pretty(&json!({"id":case.id,"passed":true,"k":k,"coefficient_rows":case.cells.len(),"physical_range_rows":1usize<<B,"digit_bits":B,"operations":case.inputs.len(),"boundary_operations_checked":case.boundary_inputs.len(),"witness_tampering_rejected":rejected,"wrong_public_rejected":true,"corrupt_proof_rejected":true,"changed_table_key_rejected":true,"proof_bytes":proof.len(),"single_proof_seconds_not_benchmark":seconds,"no_wrap_bound":"<2^140 < BN254 scalar modulus; coefficients<2^40, widths<2^24, offsets constrained, outputs biased 48-bit, remainder 96-bit","scope":"public integer GELU and exp evaluations only; excludes attention max/mask/subtraction, softmax division and model"}))?)?;
    println!("{} joint proof passed, {} operations",case.id,case.inputs.len());Ok(())
}

#[cfg(target_os="macos")]
#[allow(deprecated)]fn rss()->u64{unsafe{let mut i:libc::mach_task_basic_info_data_t=std::mem::zeroed();let mut n=libc::MACH_TASK_BASIC_INFO_COUNT;assert_eq!(libc::task_info(libc::mach_task_self(),libc::MACH_TASK_BASIC_INFO,&mut i as *mut _ as *mut libc::integer_t,&mut n),0);i.resident_size}}
#[cfg(not(target_os="macos"))]fn rss()->u64{let s=fs::read_to_string("/proc/self/status").unwrap();s.lines().find(|s|s.starts_with("VmRSS:")).unwrap().split_whitespace().nth(1).unwrap().parse::<u64>().unwrap()*1024}

fn run<const B:usize>()->Result<(),Box<dyn std::error::Error>>{
    let args:Vec<_>=std::env::args().collect();
    if args[1]=="verify_timing"{
        let out=Path::new(&args[2]);let metadata:serde_json::Value=serde_json::from_slice(&fs::read(out.join("timing.json"))?)?;
        let public:Vec<Input>=serde_json::from_slice(&fs::read(out.join("public.json"))?)?;
        let params=ParamsKZG::<Bn256>::read_custom(&mut fs::File::open(metadata["params_path"].as_str().unwrap())?,SerdeFormat::Processed)?;
        let vk=VerifyingKey::<G1Affine>::read::<_,Joint<B>>(&mut fs::File::open(out.join("vk.bin"))?,SerdeFormat::Processed)?;
        for trial in 0..2{verify(&params,&vk,&fs::read(out.join(format!("trial_{trial}.proof")))?,&instance(&public))?;}
        fs::write(out.join("independent_verification.json"),serde_json::to_vec_pretty(&json!({"passed":true,"proofs_checked":2,"loaded_witness":false}))?)?;
        return Ok(());
    }
    if args[1]!="bench"{return correctness_main::<B>();}
    let source=Path::new(&args[2]);let out=Path::new(&args[3]);let parameter_root=Path::new(&args[4]);
    let case:Case=serde_json::from_slice(&fs::read(source)?)?;
    assert_table_cap::<B>(&case.cells);
    for c in &case.cells{
        assert!([1,2].contains(&c.kind)&&c.width>0&&c.width<(1<<24));
        assert!(c.coefficients.len()==4&&c.coefficients.iter().all(|v|v.unsigned_abs()<(1<<40)));
    }
    assert!(case.cells.iter().all(|c|c.left_value.unsigned_abs()<(1<<47)&&c.right_value.unsigned_abs()<(1<<47)));
    assert!(!case.inputs.is_empty());
    let circuit=Joint::<B>{table:case.cells.clone(),rows:case.inputs.iter().map(|r|Some(row::<B>(&case.cells,r))).collect()};
    let public=instance(&case.inputs);let k=k_for(&circuit);
    MockProver::run(k,&circuit,public.clone())?.assert_satisfied();
    fs::create_dir(out)?;fs::create_dir_all(parameter_root)?;
    let param_path=parameter_root.join(format!("k{k}.bin"));
    let params=if param_path.exists(){ParamsKZG::<Bn256>::read_custom(&mut fs::File::open(&param_path)?,SerdeFormat::Processed)?}else{
        let p=ParamsKZG::<Bn256>::setup(k,OsRng);p.write_custom(&mut fs::File::create(&param_path)?,SerdeFormat::Processed)?;p
    };
    assert_eq!(params.k(),k);
    let vk=keygen_vk(&params,&circuit.without_witnesses())?;let pk=keygen_pk(&params,vk,&circuit.without_witnesses())?;
    pk.get_vk().write(&mut fs::File::create(out.join("vk.bin"))?,SerdeFormat::Processed)?;
    let inst:Vec<&[Fr]>=public.iter().map(|r|r.as_slice()).collect();
    let mut cs=ConstraintSystem::<Fr>::default();Joint::<B>::configure(&mut cs);
    let mut measurements=Vec::new();
    for trial in 0..2{
        // Construct witness/circuit/transcript before starting the timer.
        let circuits=[circuit.clone()];let mut transcript=Blake2bWrite::<_,G1Affine,Challenge255<G1Affine>>::init(vec![]);
        let flag=Arc::new(AtomicBool::new(false));let stop=flag.clone();
        let sampler=thread::spawn(move||{let mut v=Vec::new();while !stop.load(Ordering::Acquire){v.push((Instant::now(),rss()));thread::sleep(Duration::from_millis(1));}v});
        let before=rss();let start=Instant::now();
        let result=create_proof::<KZGCommitmentScheme<Bn256>,ProverSHPLONK<'_,Bn256>,Challenge255<G1Affine>,_,Blake2bWrite<Vec<u8>,G1Affine,Challenge255<G1Affine>>,_>(&params,&pk,&circuits,&[inst.as_slice()],OsRng,&mut transcript);
        let proof=transcript.finalize();let end=Instant::now();let after=rss();flag.store(true,Ordering::Release);let sampled=sampler.join().unwrap();result?;
        let seconds=(end-start).as_secs_f64();let mut trace=vec![(0.,before)];
        trace.extend(sampled.into_iter().filter(|(t,_)|*t>=start&&*t<=end).map(|(t,v)|((t-start).as_secs_f64(),v)));trace.push((seconds,after));
        let peak=trace.iter().map(|r|r.1).max().unwrap();let max_gap=trace.windows(2).map(|w|w[1].0-w[0].0).fold(0.,f64::max);
        fs::write(out.join(format!("trial_{trial}_rss.json")),serde_json::to_vec(&trace)?)?;
        verify(&params,pk.get_vk(),&proof,&public)?;
        let mut wrong=public.clone();wrong[2][0]+=Fr::ONE;assert!(verify(&params,pk.get_vk(),&proof,&wrong).is_err());
        fs::write(out.join(format!("trial_{trial}.proof")),&proof)?;
        measurements.push(json!({"trial":trial,"warmup":trial==0,"seconds":seconds,"peak_rss_bytes":peak,"before_rss_bytes":before,"max_sampling_gap_seconds":max_gap,"proof_bytes":proof.len(),"verified":true,"wrong_output_rejected":true}));
    }
    fs::write(out.join("public.json"),serde_json::to_vec_pretty(&case.inputs)?)?;
    fs::write(out.join("timing.json"),serde_json::to_vec_pretty(&json!({"id":case.id,"k":k,"domain_rows":1usize<<k,"gelu_table_rows":case.cells.iter().filter(|r|r.kind==1).count(),"exp_table_rows":case.cells.iter().filter(|r|r.kind==2).count(),"independent_coefficient_tables":2,"function_rows":case.cells.len(),"range_lookup_rows":1usize<<B,"digit_bits":B,"inputs":case.inputs.len(),"fixed_columns":cs.num_fixed_columns(),"instance_columns":cs.num_instance_columns(),"advice_columns":cs.num_advice_columns(),"lookup_arguments":cs.lookups().len(),"constraint_degree":cs.degree(),"trials":measurements,"timing_scope":"create_proof through transcript.finalize; excludes setup, keygen, witness construction, verification and writes","params_path":param_path}))?)?;
    println!("{}: {} inputs, k{}, warmup and timed proof verified",case.id,case.inputs.len(),k);Ok(())
}

fn main()->Result<(),Box<dyn std::error::Error>>{
    // The runner freezes one shared radix per comparison block before timing.
    let bits:usize=std::env::var("RANGE_DIGIT_BITS")?.parse()?;
    match bits {1=>run::<1>(),2=>run::<2>(),4=>run::<4>(),8=>run::<8>(),_=>panic!("unsupported digit bits")}
}
