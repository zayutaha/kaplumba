const assert = require("node:assert/strict");
const {Builder} = require("selenium-webdriver");
const firefox = require("selenium-webdriver/firefox");

const base = process.env.STUDIO_URL || "http://127.0.0.1:18821";
const baseline = process.argv.includes("--baseline");
const selection = process.argv.includes("--selection");
const quickOnly = process.argv.includes("--quick");
async function main() {
  const driver = await new Builder().forBrowser("firefox")
    .setFirefoxOptions(new firefox.Options().addArguments("-headless")
      .setBinary("/Applications/Firefox.app/Contents/MacOS/firefox"))
    .setFirefoxService(new firefox.ServiceBuilder("/opt/homebrew/bin/geckodriver")).build();
  const js = (fn,...args) => driver.executeScript(fn,...args);
  try {
    await driver.get(base);
    await driver.wait(() => js(() => document.querySelector("#dot")?.classList.contains("ok")), 20000);
    await js(limit => {
      window.requests = [];
      window.providerCalls = [];
      const orig = window.fetch;
      window.fetch = (url, options) => {
        if (url === "/studio/tool") {
          const request = JSON.parse(options.body);
          window.providerCalls.push(request);
          if (request.name === "find_urls" || request.name === "read_page") {
            return Promise.resolve(Response.json({ok:true,output:
              "Benchmark notes: Example Primary Report documents Apple M-series performance at https://example.com/report. Results differ by workload and power limits.",
              sources:[{url:"https://example.com/report",title:"Example Primary Report"}]}));
          }
        }
        if (String(url).startsWith("https://en.wikipedia.org/w/api.php?")) window.providerCalls.push({wiki:true});
        if (url === "/v1/chat/completions") {
          const request = JSON.parse(options.body);
          if (request.stream) window.requests.push(request);
          if (limit && request.stream) return orig(url, {...options,body:JSON.stringify({...request,max_tokens:limit})});
        }
        return orig(url, options);
      };
    },Number(process.env.STUDIO_TEST_MAX_TOKENS||0));
    async function ask(text) {
      const index = await js(() => window.requests.length);
      await js(value => {
        const box = document.querySelector("#input");
        box.value = value;
        box.dispatchEvent(new Event("input"));
        document.querySelector("#send").click();
      }, text);
      await driver.wait(() => js(i => window.requests.length > i && !document.querySelector(".msg.busy"), index), 150000);
      return js(i => {
        const answer = [...document.querySelectorAll(".msg")].at(-1);
        return {request:window.requests[i],answer:answer?.innerText,
          math:answer?.querySelectorAll(".katex").length,
          displayMath:answer?.querySelectorAll(".katex-display").length};
      },index);
    }
    if(selection){
      for(const text of [
        "Deeps earch about quantizing KV cache in Inkling Mini. Check sources before answering.",
        "Investigate Apple M-series memory bandwidth across chips. Compare independent sources and report your findings.",
      ]){
        await driver.get(base);
        await driver.wait(() => js(() => document.querySelector("#dot")?.classList.contains("ok")),20000);
        await js(value => {
          window.searchModes = [];
          const orig = window.fetch;
          window.fetch = (url, options) => {
            if(url==="/studio/tool"){
              const request=JSON.parse(options.body);
              if(request.name==="find_urls"){
                window.searchModes.push(request.arguments.mode);
                return Promise.resolve(Response.json({ok:true,output:"Fixture search result.",sources:[]}));
              }
            }
            return orig(url,options);
          };
          const input=document.querySelector("#input");
          input.value=value;
          input.dispatchEvent(new Event("input"));
          document.querySelector("#send").click();
        },text);
        await driver.wait(() => js(() => window.searchModes.length>0),65000);
        assert.deepEqual(await js(() => window.searchModes.slice(0,1)),["deep"],text);
        await js(() => { if(document.querySelector(".msg.busy")) document.querySelector("#send").click(); });
        await driver.wait(() => js(() => !document.querySelector(".msg.busy")),10000);
      }
      console.log("The model selected deep mode for both a misspelling and a request phrased without a trigger.");
      return;
    }
    const math = await ask("Format x squared inline and y equals two as a displayed expression. Add no other content.");
    assert.match(math.answer,/2/);
    assert.ok(math.math>=2 && math.displayMath>=1);
    const prompt = await driver.executeAsyncScript(function(body,done){
      body._splash_token_ids = true;
      for (const field of ["stream","stream_options","return_progress"]) delete body[field];
      fetch("/apply-template",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)})
        .then(r=>r.json()).then(p=>done(p.prompt_tokens?.length)).catch(()=>done(null));
    },math.request);
    assert.ok(prompt > 0);
    console.log(JSON.stringify({stage:baseline?"baseline":"after",promptTokens:prompt,
      systemCharacters:math.request.messages[0].content.length,
      math:math.answer}));
    if (baseline) return;

    if(!quickOnly){
      const unclear = await ask("Deeps earch the options for me. I haven't told you what the options are yet.");
      assert.match(unclear.answer,/\?/);
      assert.equal(await js(() => window.providerCalls.length),0);
      const researched = await ask("Apple M-series performance for running models locally. Compare bandwidth, performance and memory.");
      const calls = await js(() => window.providerCalls);
      assert.ok(calls.some(call=>call.name==="find_urls"&&call.arguments.mode==="deep"), JSON.stringify(calls));
      assert.ok(calls.some(call=>call.wiki));
      assert.ok(calls.some(call=>call.name==="read_page"));
      assert.match(researched.answer,/Deep search/);
      const followup = await ask("Reply exactly with Done.");
      assert.doesNotMatch(JSON.stringify(followup.request.messages.slice(-2)),/Deep Search/);
      assert.equal(researched.request.messages[0].content,followup.request.messages[0].content);
      assert.deepEqual(researched.request.tools,followup.request.tools);
      console.log("Browser Deep Search clarified, used both providers, read sources and returned to ordinary mode.");
    }
    await js(() => {
      window.providerCalls = [];
      document.querySelector("#searchPill").click();
    });
    await ask("Search for the benchmark report and reply in one sentence with its link.");
    const quickSearch = await js(() => window.providerCalls);
    assert.ok(quickSearch.some(call=>call.name==="find_urls"&&call.arguments.mode==="quick"));
    assert.ok(!quickSearch.some(call=>call.wiki));
    await js(() => document.querySelector("#quickAnswerPill").click());
    const quickAnswer = await ask("Reply exactly with Done.");
    assert.equal(quickAnswer.request.thinking_token_budget,32);
    console.log("Ordinary search used quick mode. Quick answer retained its separate budget.");
  } finally {
    await driver.quit();
  }
}
main().catch(error=>{console.error(error); process.exitCode=1;});
