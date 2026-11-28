#!/usr/bin/env ruby
# Direct llama.cpp benchmark client. Live mode talks only to an already-running server.
require 'json'
require 'net/http'
require 'optparse'
require 'digest'
require 'uri'

module InklingBench
  module_function

  def parse_json(body, label)
    JSON.parse(body).tap do |v|
      raise "#{label}: expected JSON object" unless v.is_a?(Hash)
      raise "#{label}: server error: #{v['error']}" if v.key?('error')
    end
  rescue JSON::ParserError => e
    raise "#{label}: malformed JSON: #{e.message}"
  end

  def token_count(response)
    tokens = response.fetch('tokens') { raise '/tokenize response missing tokens' }
    raise '/tokenize tokens must be an array' unless tokens.is_a?(Array)
    tokens.length
  end

  def completion_result(response)
    timings = response.fetch('timings') { raise '/completion response missing timings' }
    raise '/completion timings must be an object' unless timings.is_a?(Hash)
    %w[prompt_n prompt_ms prompt_per_second predicted_n predicted_ms predicted_per_second].each do |k|
      raise "/completion timings missing #{k}" unless timings.key?(k)
    end
    response
  end

  def request(base, path, body = nil)
    uri = URI.join(base.end_with?('/') ? base : base + '/', path.sub(%r{^/}, ''))
    req = body ? Net::HTTP::Post.new(uri) : Net::HTTP::Get.new(uri)
    req['Content-Type'] = 'application/json' if body
    req.body = JSON.generate(body) if body
    start = Process.clock_gettime(Process::CLOCK_MONOTONIC)
    res = Net::HTTP.start(uri.host, uri.port, use_ssl: uri.scheme == 'https') { |http| http.request(req) }
    elapsed = (Process.clock_gettime(Process::CLOCK_MONOTONIC) - start) * 1000
    raise "#{path}: HTTP #{res.code}: #{res.body}" unless res.is_a?(Net::HTTPSuccess)
    [res.body, elapsed]
  end

  def identity(path)
    raise "missing model file: #{path}" unless File.file?(path)
    { path: File.expand_path(path), size: File.size(path), sha256: Digest::SHA256.file(path).hexdigest }
  end

  def prompt_for(base, messages)
    body, = request(base, '/apply-template', { messages: messages })
    prompt = parse_json(body, '/apply-template').fetch('prompt')
    raise '/apply-template prompt must be a string' unless prompt.is_a?(String)
    tok_body, = request(base, '/tokenize', { content: prompt, add_special: false, parse_special: true })
    [prompt, token_count(parse_json(tok_body, '/tokenize'))]
  end

  def completion(base, prompt, n_predict:, sampled: false, seed: nil)
    payload = { prompt: prompt, n_predict: n_predict, cache_prompt: false, stream: false }
    payload.merge!(temperature: 0.7, top_p: 0.95, top_k: 20, seed: seed) if sampled
    started = Process.clock_gettime(Process::CLOCK_MONOTONIC)
    body, = request(base, '/completion', payload)
    client_ms = (Process.clock_gettime(Process::CLOCK_MONOTONIC) - started) * 1000
    result = completion_result(parse_json(body, '/completion'))
    { response: result, client_ms: client_ms }
  end

  def self_check
    raise unless token_count({ 'tokens' => [4, 8] }) == 2
    valid = { 'timings' => %w[prompt_n prompt_ms prompt_per_second predicted_n predicted_ms predicted_per_second].to_h { |k| [k, 1] } }
    completion_result(valid)
    { 'error' => 'bad request' }.then { |x| parse_json(JSON.generate(x), '/fixture') rescue $!.message.include?('server error') or raise }
    %W[{} {"tokens":false}].each do |json|
      begin
        token_count(parse_json(json, '/tokenize'))
        raise "accepted malformed fixture #{json}"
      rescue RuntimeError
        # expected diagnostic
      end
    end
    begin
      completion_result({})
      raise 'accepted missing timings'
    rescue RuntimeError => e
      raise unless e.message.include?('missing timings')
    end
    puts 'fixtures: ok'
  end
end

options = { mode: 'dry-run' }
OptionParser.new do |o|
  o.banner = 'ruby bench.rb [--dry-run|--fixtures|--live URL] [--target PATH --drafter PATH]'
  o.on('--dry-run') { options[:mode] = 'dry-run' }
  o.on('--fixtures') { options[:mode] = 'fixtures' }
  o.on('--live URL') { |v| options[:mode] = 'live'; options[:url] = v }
  o.on('--target PATH') { |v| options[:target] = v }
  o.on('--drafter PATH') { |v| options[:drafter] = v }
end.parse!

if options[:target] || options[:drafter]
  abort 'both --target and --drafter are required' unless options[:target] && options[:drafter]
  puts JSON.pretty_generate(target: InklingBench.identity(options[:target]), drafter: InklingBench.identity(options[:drafter]))
end
case options[:mode]
when 'fixtures' then InklingBench.self_check
when 'dry-run'
  puts 'dry-run: no network or model access'
  [1024, 2048, 8192, 16384].each { |n| puts "prefill tokens=#{n} repeats=3 cache_prompt=false n_predict=0" }
  %w[prose code followup_8k].each { |kind| [1234, 31415, 27182].each { |seed| puts "decode category=#{kind} seed=#{seed} tokens=256 temperature=0.7 top_p=0.95 top_k=20" } }
when 'live'
  abort 'live mode requires --target and --drafter for identity checks' unless options[:target] && options[:drafter]
  messages = [{ role: 'user', content: 'Explain the theory of relativity.' }]
  prompt, count = InklingBench.prompt_for(options[:url], messages)
  puts "prompt_tokens=#{count}"
  result = InklingBench.completion(options[:url], prompt, n_predict: 0)[:response]
  puts JSON.pretty_generate(result)
else abort 'unknown mode'
end
