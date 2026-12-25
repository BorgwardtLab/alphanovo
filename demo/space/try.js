const byId=id=>document.getElementById(id)
const examples=JSON.parse(byId('recorded').textContent)
const offline=!select('[data-inference]')||!['http:','https:'].includes(location.protocol)
const fileInput=byId('upload'),energy=byId('nce'),instrument=byId('instrument')
const muscle='muscle-4386'
const acquisitions={
  [muscle]:'Bruker .d from PXD028435, AK at landing (4386)',
  'muscle-4383':'Bruker .d from PXD028435, A02 at landing (4383)',
  'muscle-4385':'Bruker .d from PXD028435, AK before flight (4385)',
  unknown:'Thermo RAW from PXD006939'
}
const options=new URLSearchParams(location.search)
const stories={
  LPATATMSL:['misses','This nine-mer comes from human EBI3. Scan 49520 contains the peptide that maps to Epstein–Barr virus.','Compare the human and viral peptides'],
  GENQSPVELHTK:['ca3','The reference peptide from carbonic anhydrase III has valine at position 31. Compare y5 and y6 with precursor 37572.','Compare the carbonic anhydrase spectra',[6,7]],
  GENQSPIELHTK:['ca3','The y6 ion shifts by 14 Da while y5 stays fixed. The change maps to residue 31, the site of the annotated Val31Ile substitution.','Locate the 14 Da shift',[6,7]],
  KLSVADQEK:['eno85','This β-enolase peptide carries alanine at position 85. AlphaNovo found the same sequence in all 30 muscle runs.','Compare β-enolase at position 85',[4,5]],
  KLSVVDQEK:['eno85','The reference β-enolase peptide carries valine at position 85. The alanine peptide occurs in the same digest.','Compare β-enolase at position 85',[4,5]],
  HHESHAKVM:['host','The human reference contains this nine-residue peptide in TBC1D7. Which other proteins appear in the full run?','Investigate the unlabeled sample'],
  TTARKPVTR:['host','This nine-residue peptide maps to DLGAP5. Inspect the antigen receptor peptides in the full run.','Check the receptor peptides'],
  YVISKHRAR:['variants','The human reference contains this peptide from CD21. In scan 6723, glutamate replaces alanine at the eighth position.','Compare the two CD21 peptides',[7,8]],
  YVISKHRER:['variants','This peptide from CD21 spans rs17617. Scan 6609 has alanine at position 1003 of CD21 and this scan has glutamate.','Compare both CD21 spectra',[7,8]],
  VPASLMVSL:['host','CD79A encodes one signalling chain of the B-cell receptor. This nine-mer appears in two spectra.','Find both receptor chains'],
  RIWQSPRFL:['host','This nine-mer maps to CD79B, the second signalling chain of the B-cell receptor.','Find both receptor chains'],
  RIWQSPRFI:['host','Isoleucine and leucine have the same mass. This sequence and the one in scan 37918 both map to CD79B.','Find both receptor chains'],
  RLATVLPGLEV:['misses','Three Epstein–Barr virus strains encode this peptide. The reference human proteome has no match.','Inspect the viral match'],
  VSWPGRGEPR:['hla','AlphaNovo reads the same HLA-C sequence in scans 20867 (3+) and 20899 (2+). The third residue is tryptophan in both spectra.','Compare the HLA variants',[2,3]],
  DAYDGKDYIALK:['comparison','This fragment of HLA-A ends in lysine. Two cell lines in the study carry the matching allele.','Compare HLA types',[11,12]],
  VDDTQFVRFDSDAASPRTEPR:['comparison','This HLA-B peptide spans position 69. Scan 35145 ends at the same threonine that appears here before EPR.','Compare the 12 overlapping HLA-B peptides',[17,18]],
  DDTQFVRFDSDAASPRT:['comparison','The final threonine is residue 69 of HLA-B. Scan 33011 extends the same sequence at both ends.','Compare the 12 overlapping HLA-B peptides',[16,17]],
  VDDTQFVRFDSDAASPRGEPREP:['hla','This peptide covers a second substitution in HLA-C. It comes from a different region of the protein than VSWPGRGEPR.','Compare the HLA variants',[21,22]],
  EDLRPSAPQQEGVASK:['sncg','AlphaNovo reads valine at position 110 of γ-synuclein in both precursors, 35455 and 35584. The reference sequence has glutamate.','Compare the two precursor masses and y ions',[12,13]],
  PATTAYLHTEPESGK:['sequence','The first nine residues map to the extension of tau exon 4a. Follow y6, y7 and y8 from the shared sequence EPESGK into the extension.','Map the peptide to both tau sequences',[0,9]],
  PGAIAIHHPNVAEK:['enzymes','This peptide matches Lys-C. Eleven other peptides from the enzyme end at the same lysine.','Align all twelve Lys-C peptides'],
  LGEHNIDVLEGNEQFINAAK:['enzymes','This peptide matches trypsin. Both trypsin and Lys-C were used to digest the muscle samples.','Check the digestion enzymes'],
  AVENINNTLGPALLQK:['enolase','The reference β-enolase sequence has asparagine at residue 71. Compare the b6 and b7 peaks with the serine sequence in precursor 94512.','Compare both forms of β-enolase',[6,7]],
  AVENINSTLGPALLQK:['enolase','AlphaNovo sequenced the Ser71 form of β-enolase in both astronauts. The published search reported only the Asn71 peptide.','Compare both forms of β-enolase',[6,7]],
  FVDSTVVASVTIIDR:['origins','This peptide maps to residues 78–92 of rubber elongation factor. Another spectrum from the same injection covers residues 43–58.'],
  SGPLQPGVDIIEGPVK:['origins','This peptide maps to residues 43–58 of rubber elongation factor. Compare it with the second peptide from this protein in precursor 98844.'],
  TPVVVPPFLQPEV:['origins','This sequence matches bovine β-casein. All five injections of this digest also contain peptides from the rubber tree.'],
  VYVEELKPTPEGDLEILLQK:['origins','This β-lactoglobulin peptide matches both cattle and water buffalo. It appears in all five injections of this digest.'],
  TVNALEVELQAQHNLR:['origins','Both contaminant libraries match this sequence to two sheep keratins.'],
  VIQPQGLLVPR:['origins','This sequence matches rice glutelin, a seed storage protein. The same injection also contains a peptide from starch synthase.'],
  ILNLNNNPYFK:['origins','This sequence matches starch synthase in several rice varieties. The same digest contains twelve peptides from rice glutelins.']
}
let source,upload,selected
function download(link,text,filename){
  if(link.href.startsWith('blob:'))URL.revokeObjectURL(link.href)
  link.href=URL.createObjectURL(new Blob([text],{type:'text/csv;charset=utf-8'}))
  link.download=filename
}
function message(text=''){
  byId('error').hidden=!text
  byId('error').textContent=text
}
function sequenceText(element,peptide){
  element.textContent=peptide||'Unassigned'
  const range=stories[peptide]?.[3]
  if(!source||!range)return
  const [start,end]=range
  const site=document.createElement('mark')
  site.dataset.residue=site.textContent=peptide.slice(start,end)
  element.replaceChildren(peptide.slice(0,start),site,peptide.slice(end))
}
function show(data,recorded){
  const n=data.predictions.length
  byId('results').hidden=false
  byId('result-title').textContent=recorded?'Saved predictions':'Live predictions'
  const identifier=source==='unknown'?'Scan':source?'Precursor':'ID'
  byId('id-type').textContent=identifier
  byId('result-note').textContent=`${n} ${n===1?'spectrum':'spectra'} (${data.instrument}, NCE ${data.nce})`
  download(byId('csv'),data.csv,(source||'input')+'_predictions.csv')
  byId('rows').replaceChildren()
  function pick(row,tr){
    selected=row.spec_idx
    if(source&&location.protocol!=='file:'){
      const query=new URLSearchParams({example:source,scan:selected})
      history.replaceState(null,'','?'+query)
    }
    const peptide=row.peptide_prediction_detokenized
    for(const entry of all('#rows tr')){
      const active=entry===tr
      entry.classList.toggle('picked',active)
      select('button',entry).setAttribute('aria-pressed',String(active))
    }
    const note=byId('interpretation'),story=byId('story')
    const match=source?stories[peptide]:null
    note.textContent=match?match[1]:''
    note.hidden=!note.textContent
    story.hidden=!match
    if(match){
      story.href=(source==='unknown'?'sample.html#':'digest.html#')+match[0]
      story.textContent=match[2]||'Compare all six biopsies'
    }
    const plot=data.plots[selected]
    byId('plot').hidden=!plot
    byId('no-plot').hidden=!!plot
    if(!plot)return
    sequenceText(byId('sequence'),peptide)
    byId('precursor').textContent=`${identifier} ${selected}, ${row.prec_mz.toFixed(4)} m/z (${row.prec_charge}+)`
    byId('mirror-img').src='data:image/svg+xml;base64,'+plot.svg
    byId('mirror-img').alt=peptide+', observed fragments and predicted intensities'
    const magnify=select('#plot .magnify')
    magnify.setAttribute('aria-pressed','false')
    magnify.setAttribute('aria-label','Enlarge the mirror plot')
    byId('matches').textContent=`${plot.found} of ${plot.total} plotted ions matched`
    for(const key of ['fragments','peaks'])download(byId(key),plot[key],selected+'_'+key+'.csv')
  }
  const rows=[...data.predictions]
  if(source===muscle){
    const order=[93262,94512,29753,37572,15954,38343,35455,35584,54350,86682]
    rows.sort((a,b)=>order.indexOf(a.spec_idx)-order.indexOf(b.spec_idx))
  }
  for(const row of rows){
    const tr=byId('rows').insertRow()
    const seq=document.createElement('button')
    seq.type='button'
    seq.setAttribute('aria-pressed','false')
    sequenceText(seq,row.peptide_prediction_detokenized)
    tr.insertCell().textContent=row.spec_idx
    tr.insertCell().append(seq)
    tr.insertCell().textContent=row.prec_charge+'+'
    tr.insertCell().textContent=row.calibrated_score===null?'N/A':row.calibrated_score.toFixed(3)
    tr.onclick=()=>pick(row,tr)
    if(selected===row.spec_idx)pick(row,tr)
  }
  if(!select('#rows .picked'))select('#rows tr')?.click()
}
function choose(name,file){
  source=name
  upload=file
  message()
  byId('status').textContent=''
  byId('results').hidden=true
  byId('privacy').hidden=!file
  byId('mirror-settings').hidden=!file
  byId('filename').hidden=!file
  byId('example-download').hidden=!!file
  byId('browse').setAttribute('aria-pressed',String(!!file))
  for(const button of all('[data-example]'))button.setAttribute('aria-pressed',String(button.dataset.example===name))
  selected=undefined
  byId('input-path').textContent=file?'input.mgf':name+'.hdf'
  byId('output-path').textContent='results/'+(name||'input')
  byId('csv-path').textContent=(name||'input')+'_predictions.csv'
  byId('input-help').textContent=file?'Save your MGF as input.mgf to use the command as written.':'Download the HDF above. It retains the isolation windows from the original run.'
  if(file){
    energy.value=''
    byId('filename').textContent=file.name
    byId('acquisition').textContent=(file.size/1024).toFixed(1)+' KiB'
    return
  }
  const data=examples[name],link=byId('example-download')
  const label=name+'.hdf'
  link.href='examples/'+label
  link.download=label
  link.textContent='Download '+label
  byId('acquisition').textContent=acquisitions[name]
  instrument.value=data.instrument
  energy.value=data.nce
  if(name===preset)selected=Number(options.get('scan'))
  if(!selected&&name===muscle)selected=93262
  if(!selected&&name==='muscle-4385')selected=87653
  show(data,true)
}
function accept(file){
  if(!file)return
  if(!/\.mgf$/i.test(file.name)||!file.size||file.size>2*1024**2){
    if(upload)choose(muscle)
    return message('Choose a nonempty file ending in .mgf, up to 2 MiB.')
  }
  choose(null,file)
}
byId('browse').onclick=()=>fileInput.click()
fileInput.onchange=()=>{
  accept(fileInput.files[0])
  fileInput.value=''
}
instrument.onchange=()=>{energy.value=''}
for(const button of all('[data-example]'))button.onclick=()=>choose(button.dataset.example)
for(const type of ['dragover','drop'])byId('sequence-form').addEventListener(type,event=>{
  event.preventDefault()
  if(type==='drop'&&!offline&&!byId('sources').disabled)accept(event.dataTransfer.files[0])
})
byId('sequence-form').onsubmit=async event=>{
  event.preventDefault()
  if(offline||byId('sources').disabled)return
  byId('sources').disabled=true
  byId('results').hidden=true
  byId('status').textContent='Sequencing spectra and drawing mirrors…'
  message()
  try{
    const query=new URLSearchParams({instrument:instrument.value})
    if(source)query.set('example',source)
    if(energy.value)query.set('nce',energy.value)
    const response=await fetch('api/predict?'+query,{method:'POST',headers:{'Content-Type':'application/octet-stream'},body:upload})
    if(!response.headers.get('Content-Type')?.includes('application/json'))throw new Error('The sequencing service is unavailable. Start the Docker Space to run inference.')
    const data=await response.json()
    if(!response.ok)throw new Error(data.error)
    show(data,false)
  }catch(error){
    message(error.message)
  }finally{
    byId('status').textContent=''
    byId('sources').disabled=false
  }
}
byId('offline').hidden=!offline
byId('live-intro').hidden=offline
byId('browse').hidden=offline
byId('browse').disabled=offline
select('.submit-row').hidden=offline
const requested=options.get('example')
const preset=Object.hasOwn(examples,requested)?requested:location.hash==='#unknown'?'unknown':muscle
choose(preset)
byId('sources').disabled=false
