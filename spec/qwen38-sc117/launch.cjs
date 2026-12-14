const fs=require('node:fs')
const home=process.env.HOME+'/.kaplumba'
const runtime=home+'/studio-runtime/python/bin/python3'
const orig=fs.readFileSync(runtime,'utf8')
const settings=fs.readFileSync(home+'/bin/splash-chat','utf8').split('ENGINE_ENV = {')[1].split('\n}')[0].replace(/^\s*#.*$/gm,'')
const env=JSON.parse('{'+settings.replace(/,\s*$/,'')+'}')
if(!env.SPLASH_PROJ_OVERLAP||env.SPLASH_EXPERT_READ_AHEAD!=='bounded:12')throw Error('Unexpected Strata profile')
const keys=process.argv.slice(2)
if(keys.length!==2||keys.some(k=>!/^[0-9a-f]{64}$/.test(k))||keys[0]===keys[1])throw Error('Two prepared selections required')
const exportsList=Object.entries(env).map(([k,v])=>{
 if(!/^SPLASH_[A-Z0-9_]+$/.test(k)||!/^[a-z0-9_,.:+-]+$/i.test(v))throw Error(k)
 return 'export '+k+'='+v
})
const script=fs.readFileSync('profile.sh','utf8').replace('SELECTIONS',keys.join('|')).replace('SETTINGS',exportsList.join('\n    '))
if(orig.includes('stack-s110'))throw Error('Already installed')
const file=runtime+'.sc117-new'
fs.writeFileSync(file,script+orig,{mode:0o755})
require('node:child_process').execFileSync('sh',['-n',file])
if(process.env.INSTALL==='1'){
 fs.copyFileSync(runtime,runtime+'.before-sc117',fs.constants.COPYFILE_EXCL)
 fs.renameSync(file,runtime)
}
