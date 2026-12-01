// Driver only. Circuit and arithmetic are copied verbatim from the verified central benchmark.
fn process_peak_rss() -> u64 {
    unsafe {
        let mut usage: libc::rusage = std::mem::zeroed();
        assert_eq!(libc::getrusage(libc::RUSAGE_SELF, &mut usage), 0);
        #[cfg(target_os="macos")] { usage.ru_maxrss as u64 }
        #[cfg(not(target_os="macos"))] { usage.ru_maxrss as u64 * 1024 }
    }
}
fn chunk(inputs: &[Input], start: usize, batch: usize) -> Vec<Input> {
    let mut v=inputs[start..inputs.len().min(start+batch)].to_vec();
    let pad=v.last().unwrap().clone(); v.resize(batch,pad); v
}
fn stream(args: &[String]) -> Result<(),Box<dyn std::error::Error>> {
    const P:usize=22; const H:usize=2;
    if args[1]=="prepare" {
        let params=ParamsKZG::<Bn256>::read_custom(&mut fs::File::open(&args[2])?,SerdeFormat::Processed)?;
        let out=Path::new(&args[3]);fs::create_dir(out)?;
        for k in [8,10,15] {let mut small=params.clone();small.downsize(k);small.write_custom(&mut fs::File::create(out.join(format!("k{k}.bin")))?,SerdeFormat::Processed)?;}
        return Ok(());
    }
    if args[1]=="verify_stream" {
        let out=Path::new(&args[2]);let m:serde_json::Value=serde_json::from_slice(&fs::read(out.join("timing.json"))?)?;
        let all:Vec<Input>=serde_json::from_slice(&fs::read(out.join("public.json"))?)?;
        assert_eq!(all.len(),m["inputs"].as_u64().unwrap() as usize);
        let batch=m["batch_size"].as_u64().unwrap() as usize;
        let params=ParamsKZG::<Bn256>::read_custom(&mut fs::File::open(m["params_path"].as_str().unwrap())?,SerdeFormat::Processed)?;
        let vk=VerifyingKey::<G1Affine>::read::<_,Hermite<P,H>>(&mut fs::File::open(out.join("vk.bin"))?,SerdeFormat::Processed)?;
        verify(&params,&vk,&fs::read(out.join("warmup.proof"))?,&public(&chunk(&all,0,batch)))?;
        let mut checks=Vec::new();let mut elapsed=0.;let mut bytes=0;
        for (i,offset) in (0..all.len()).step_by(batch).enumerate(){
            let p=public(&chunk(&all,offset,batch));let proof=fs::read(out.join(format!("batch_{i:05}.proof")))?;
            let now=Instant::now();verify(&params,&vk,&proof,&p)?;elapsed+=now.elapsed().as_secs_f64();
            let mut wrong=p.clone();wrong[2][0]+=Fr::ONE;assert!(verify(&params,&vk,&proof,&wrong).is_err());
            bytes+=proof.len();checks.push(json!({"batch":i,"verified":true,"wrong_output_rejected":true}));
        }
        assert_eq!(bytes,m["total_proof_bytes"].as_u64().unwrap() as usize);
        assert_eq!(checks.len(),m["formal_proofs"].as_u64().unwrap() as usize);
        save(out.join("independent_verification.json"),&json!({"passed":true,"warmup_verified":true,"loaded_witness":false,"formal_proofs":checks.len(),"valid_verify_seconds":elapsed,"checks":checks}));
        println!("verified {} proofs and warmup",checks.len());return Ok(());
    }
    assert_eq!(args[1],"stream");assert_eq!(args.len(),6);
    let case:Case=serde_json::from_slice(&fs::read(&args[2])?)?;
    assert_eq!((case.power,case.shift),(P,H));assert_eq!(case.inputs.len(),30000);
    assert!(case.inputs.iter().all(|r|r.kind==1&&r.x.unsigned_abs()<(6u64<<P)));
    assert!(case.cells.len()==50||case.cells.len()==512);
    let out=Path::new(&args[3]);fs::create_dir(out)?;
    let batch:usize=args[5].parse()?;assert!(batch==192||batch==30000);
    let shape=Hermite::<P,H>{table:case.cells.clone(),rows:vec![None;batch]};let k=k_for(&shape);
    let path=fs::canonicalize(Path::new(&args[4]).join(format!("k{k}.bin")))?;
    let params=ParamsKZG::<Bn256>::read_custom(&mut fs::File::open(&path)?,SerdeFormat::Processed)?;assert_eq!(params.k(),k);
    let now=Instant::now();let vk=keygen_vk(&params,&shape)?;let pk=keygen_pk(&params,vk,&shape)?;let keygen_seconds=now.elapsed().as_secs_f64();
    pk.get_vk().write(&mut fs::File::create(out.join("vk.bin"))?,SerdeFormat::Processed)?;
    save(out.join("public.json"),&json!(case.inputs));
    let make_proof=|values:&[Input]|->Result<(Vec<u8>,f64),Box<dyn std::error::Error>>{
        let circ=circuit::<P,H>(&case,values);let p=public(values);let inst:Vec<_>=p.iter().map(|v|v.as_slice()).collect();let circuits=[circ];
        let mut transcript=Blake2bWrite::<_,G1Affine,Challenge255<G1Affine>>::init(vec![]);
        let start=Instant::now();
        create_proof::<KZGCommitmentScheme<Bn256>,ProverSHPLONK<'_,Bn256>,Challenge255<G1Affine>,_,Blake2bWrite<Vec<u8>,G1Affine,Challenge255<G1Affine>>,_>(&params,&pk,&circuits,&[inst.as_slice()],OsRng,&mut transcript)?;
        let proof=transcript.finalize();let seconds=start.elapsed().as_secs_f64();Ok((proof,seconds))
    };
    {let (proof,_)=make_proof(&chunk(&case.inputs,0,batch))?;fs::write(out.join("warmup.proof"),proof)?;}
    let stop=Arc::new(AtomicBool::new(false));let flag=stop.clone();
    let sampler=thread::spawn(move||{let mut v=Vec::new();while !flag.load(Ordering::Acquire){v.push((Instant::now(),rss()));thread::sleep(Duration::from_millis(1));}v});
    let before=rss();let begin=Instant::now();let mut total=0.;let mut bytes=0;let mut measurements=Vec::new();
    for (i,offset) in (0..case.inputs.len()).step_by(batch).enumerate(){
        let values=chunk(&case.inputs,offset,batch);let (proof,seconds)=make_proof(&values)?;total+=seconds;bytes+=proof.len();
        fs::write(out.join(format!("batch_{i:05}.proof")),&proof)?;
        measurements.push(json!({"batch":i,"offset":offset,"real_inputs":(case.inputs.len()-offset).min(batch),"proof_seconds":seconds,"proof_bytes":proof.len()}));
    }
    let end=Instant::now();let after=rss();stop.store(true,Ordering::Release);let sampled=sampler.join().unwrap();
    let lifetime_peak=process_peak_rss();let wall=(end-begin).as_secs_f64();let mut trace=vec![(0.,before)];
    trace.extend(sampled.into_iter().filter(|(t,_)|*t>=begin&&*t<=end).map(|(t,m)|((t-begin).as_secs_f64(),m)));trace.push((wall,after));
    let peak=trace.iter().map(|r|r.1).max().unwrap();let gap=trace.windows(2).map(|r|r[1].0-r[0].0).fold(0.,f64::max);
    fs::write(out.join("formal_rss.json"),serde_json::to_vec(&trace)?)?;
    let mut cs=ConstraintSystem::<Fr>::default();Hermite::<P,H>::configure(&mut cs);
    save(out.join("timing.json"),&json!({"id":case.id,"inputs":case.inputs.len(),"batch_size":batch,"formal_proofs":measurements.len(),"padded_inputs":measurements.len()*batch-case.inputs.len(),"table_rows":case.cells.len(),"k":k,"domain_rows":1usize<<k,"advice_columns":cs.num_advice_columns(),"fixed_columns":cs.num_fixed_columns(),"lookup_arguments":cs.lookups().len(),"degree":cs.degree(),"params_path":path,"keygen_seconds":keygen_seconds,"total_prove_seconds":total,"formal_wall_seconds":wall,"peak_rss_bytes":peak,"process_lifetime_peak_rss_bytes":lifetime_peak,"max_sampling_gap_seconds":gap,"total_proof_bytes":bytes,"batches":measurements,"padding_rule":"Repeat final real input, constrained and public; all original real inputs exactly once in order.","timing_scope":"Sum create_proof through finalize across all batches; excludes witness preparation, setup, warmup, writes and verification. formal_wall includes witness preparation, drops, writes and gaps.","memory_scope":"OS process lifetime high-water RSS through end of formal phase, including input/cell/params load, keygen, one-batch warmup and all formal batches. Original inputs, tables, params and keys remain resident. Also retain formal-phase 1ms target sampled RSS. No concurrent batches."}));
    println!("{} batch={} k={} proofs={} prove={:.6}s peak={:.2}MiB",case.id,batch,k,measurements.len(),total,lifetime_peak as f64/1048576.);Ok(())
}
fn main()->Result<(),Box<dyn std::error::Error>>{
    let args:Vec<String>=std::env::args().collect();
    if ["prepare","stream","verify_stream"].contains(&args[1].as_str()){stream(&args)}else{run::<22,2>(&args)}
}
