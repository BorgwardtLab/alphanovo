const select=(s,r=document)=>r.querySelector(s)
const all=(s,r=document)=>Array.from(r.querySelectorAll(s))
const guides=select('#guides')
const menu=select('#menu')
const search=select('input[type=search]',guides)
const narrow=matchMedia('(max-width: 930px)')
const links=all('a[data-index]',guides)
for(const link of all('a[href^="https://"],a[href^="http://"]')){
  link.target='_blank'
  link.rel='noopener noreferrer'
}
for(const link of all('a[href$=".zip"],a[href$=".ipynb"]')){
  if(link.origin===location.origin)link.download=''
}
function toggleMenu(show){
  document.body.classList.toggle('toggle',show===narrow.matches)
  menu.setAttribute('aria-expanded',String(show))
  guides.inert=!show
}
function searchGuides(){
  const query=search.value.toLowerCase().trim()
  for(const block of all('.group,.resources,kbd',guides))block.hidden=!!query
  select('.matches',guides).hidden=!query
  for(const link of links){
    const text=(link.textContent+' '+link.dataset.index).toLowerCase()
    link.hidden=!query.split(/\s+/).every(word=>text.includes(word))
  }
  select('.empty',guides).hidden=links.some(link=>!link.hidden)
}
toggleMenu(!narrow.matches)
narrow.addEventListener('change',()=>toggleMenu(!narrow.matches))
menu.onclick=()=>toggleMenu(guides.inert)
if(!/Mac|iPhone|iPad/.test(navigator.platform))select('kbd',guides).textContent='Ctrl K'
search.addEventListener('input',searchGuides)
search.addEventListener('keydown',event=>{
  if(event.key==='Enter'||event.key==='ArrowDown'){
    event.preventDefault()
    const first=links.find(link=>link.getClientRects().length)
    if(event.key==='Enter')first?.click()
    else first?.focus()
  }
})
document.addEventListener('click',event=>{
  if(search.value&&event.target.closest('#guides a')){
    search.value=''
    searchGuides()
  }
  if(narrow.matches&&!menu.contains(event.target)&&(!guides.contains(event.target)||event.target.closest('a')))toggleMenu(false)
})
document.addEventListener('keydown',event=>{
  if((event.metaKey||event.ctrlKey)&&event.key.toLowerCase()==='k'){
    event.preventDefault()
    toggleMenu(true)
    search.focus()
    search.select()
  }
  if(event.key==='Escape'){
    if(search.value){
      search.value=''
      searchGuides()
      search.focus()
    }else if(narrow.matches&&!guides.inert){
      toggleMenu(false)
      menu.focus()
    }else search.blur()
  }
})


for(const map of all('.injections')){
  const cells=all('button',map)
  const note=select('output',map)
  for(const cell of cells)cell.onclick=()=>{
    for(const item of cells)item.setAttribute('aria-pressed',String(item===cell))
    const title=document.createElement('strong')
    title.textContent=cell.getAttribute('aria-label')
    note.replaceChildren(title)
    for(const [i,mark] of all('i',cell).entries()){
      const run=document.createElement('span')
      const label=document.createElement('small')
      label.textContent='Injection '+(i+1)
      run.append(label,mark.dataset.count)
      note.append(run)
    }
  }
  select('[aria-pressed=true]',map).click()
}
async function clipboard(str){
  if(navigator.clipboard){
    try{await navigator.clipboard.writeText(str);return true}catch{}
  }
  const input=document.createElement('textarea')
  input.value=str
  input.style.cssText='position:fixed;left:0;top:0;width:1px;opacity:0'
  document.body.append(input)
  input.select()
  const ok=document.execCommand('copy')
  input.remove()
  return ok
}
for(const button of all('.copy')){
  const original=button.innerHTML
  button.onclick=async()=>{
    const source=select('pre',button.closest('.code'))
    if(await clipboard(source.textContent)){
      button.textContent='Copied'
      clearTimeout(button.flash)
      button.flash=setTimeout(()=>{button.innerHTML=original},1600)
    }else{
      const range=document.createRange()
      range.selectNodeContents(source)
      const selection=getSelection()
      selection.removeAllRanges()
      selection.addRange(range)
      button.textContent='Selected'
    }
  }
}
function shellPath(value, pattern=false){
  if(value.startsWith('-'))value='./'+value
  const home=value.startsWith('~/')?'~/':''
  const path=value.slice(home.length)
  const quote=s=>/^[A-Za-z0-9._:+\/@-]*$/.test(s)?s:"'"+s.replaceAll("'","'\\''")+"'"
  return home+(pattern?path.split('*').map(quote).join('*'):quote(path))
}
const form=select('.inputs')
if(form){
  const tip=select('small',form)
  const hint=tip.textContent
  const fields=all('input,textarea',form)
  function change(){
    const values=Object.fromEntries(fields.map(f=>[f.name,f.value.trim()]))
    const files=(values.digest??values.sample).split('\n').map(s=>s.trim()).filter(Boolean)
    const output=values.run??values.report
    const invalid=new Set(fields.filter(f=>!values[f.name]).map(f=>f.name))
    let error=invalid.size?'Fill in the highlighted paths.':''
    if(output&&[...files,values.search].includes(output)){
      error='Use a separate, empty directory for the output.'
      invalid.add(values.run?'run':'report')
    }
    for(const f of fields)f.setAttribute('aria-invalid',String(invalid.has(f.name)))
    for(const block of all('.code:has([data-field])')){
      let ok=true
      for(const slot of all('[data-field]',block)){
        const key=slot.dataset.field
        const value=values[key]
        if(invalid.has(key))ok=false
        if(key==='digest'||key==='sample')slot.textContent=files.map(v=>shellPath(v,true)).join(' ')
        else slot.textContent=block.classList.contains('terminal')?shellPath(value):JSON.stringify(value)
      }
      select('.copy',block).disabled=!ok
    }
    tip.textContent=error||hint
    tip.classList.toggle('warn',Boolean(error))
  }
  form.addEventListener('submit',e=>e.preventDefault())
  form.addEventListener('input',change)
  form.addEventListener('reset',()=>setTimeout(change,0))
  change()
}
function openSection(){
  const target=document.getElementById(location.hash.slice(1))
  const container=target?.closest('details')
  if(!container)return
  for(let panel=container;panel;panel=panel.parentElement.closest('details'))panel.open=true
  target.scrollIntoView()
}
window.addEventListener('hashchange',openSection)
openSection()
const toc=all('aside a[href^="#"]')
if(toc.length){
  const targets=toc.map(link=>select(link.getAttribute('href')))
  const update=()=>{
    const index=Math.max(0,targets.filter(node=>node.getBoundingClientRect().top<=155).length-1)
    toc.forEach((link,i)=>link.classList.toggle('active',i===index))
  }
  document.addEventListener('scroll',update,{passive:true})
  update()
}
for(const chart of all('.spectrum')){
  const points=JSON.parse(select('script',chart).textContent)
  const readout=select('output',chart)
  const svg=select('svg',chart)
  const cursor=select('.pointer',chart)

  let focus=points.reduce((best,p,i)=>p[1]>points[best][1]?i:best,0)
  function show(i){
    focus=Math.min(points.length-1,Math.max(0,i))
    const [mass,intensity,x,y]=points[focus]

    cursor.setAttribute('x1',x);cursor.setAttribute('x2',x)
    cursor.setAttribute('y1',y)
    cursor.setAttribute('y2',193)
    readout.textContent=mass.toFixed(4)+' m/z ('+intensity.toFixed(1)+'%)'
    svg.setAttribute('aria-valuenow',focus+1)
    svg.setAttribute('aria-valuetext',readout.textContent)
  }
  function locate(e){
    const rect=svg.getBoundingClientRect()
    const value=(e.clientX-rect.x)*740/rect.width
    let best=0
    points.forEach(([,,x],i)=>{if(Math.abs(x-value)<Math.abs(points[best][2]-value))best=i})
    show(best)
  }
  svg.addEventListener('pointermove',locate)
  svg.addEventListener('pointerdown',locate)
  svg.addEventListener('keydown',e=>{
    if(!['ArrowLeft','ArrowRight','Home','End'].includes(e.key))return
    e.preventDefault()
    show(e.key==='Home'?0:e.key==='End'?points.length-1:focus+(e.key==='ArrowRight'?1:-1))
  })
  show(focus)
}

for(const group of all('.recordings')){
  const choices=all('.selector button',group)
  const rows=all('[data-result=ions] tbody tr')
  const zoom=select('.zoom',group)
  function choose(active){
    for(const [index,button] of choices.entries()){
      const selected=button===active
      button.setAttribute('aria-pressed',String(selected))
      document.getElementById(button.getAttribute('aria-controls')).hidden=!selected
      rows[index].classList.toggle('active',selected)
    }
  }
  for(const button of choices)button.onclick=()=>choose(button)
  zoom.onclick=()=>{
    const detailed=zoom.getAttribute('aria-pressed')!=='true'
    zoom.setAttribute('aria-pressed',String(detailed))
    zoom.textContent=detailed?'Show mirror plot':'Zoom to y6–y8'
    for(const plot of all('.ionplot',group)){
      select('.full',plot).hidden=detailed
      select('.detail',plot).hidden=!detailed
    }
  }
  choose(choices.find(button=>button.getAttribute('aria-pressed')==='true'))
}

for(const button of all('.magnify')){
  button.addEventListener('click',event=>{
    const scroller=button.parentElement
    const box=button.getBoundingClientRect()
    const position=event.detail?(event.clientX-box.x)/box.width:0.5
    const larger=button.getAttribute('aria-pressed')==='false'
    button.setAttribute('aria-pressed',String(larger))
    button.setAttribute('aria-label',larger?'Fit the mirror plot':'Enlarge the mirror plot')
    scroller.scrollLeft=larger?position*(scroller.scrollWidth-scroller.clientWidth):0
  })
}
const downloads=select('.downloads')
document.addEventListener('keydown',event=>{
  if(event.key==='Escape'&&downloads.open){
    downloads.open=false
    select('summary',downloads).focus()
  }
})
document.addEventListener('click',event=>{
  if(!downloads.contains(event.target)||event.target.closest('a'))downloads.open=false
})

const peptide=select('#tau-peptide')
if(peptide){
  const locationLabel=select('output[for=tau-peptide]')
  const locate=()=>{
    for(const marker of all('.tau-map [data-hit]')){
      marker.setAttribute('visibility',marker.dataset.hit===peptide.value?'visible':'hidden')
    }
    locationLabel.textContent=peptide.selectedOptions[0].dataset.location
  }
  peptide.addEventListener('change',locate)
  locate()
}
