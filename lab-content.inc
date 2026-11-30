<h1>Numerical laboratory</h1>
<p>The book's examples are deliberately small enough to inspect. The <a href="numerical_lab.py">standard-library Python laboratory</a> tests exact identities and finite counterexamples across policy gradients, value learning, preferences, planning, adaptation and physical deployment. Run <code>python numerical_lab.py</code> from this directory. Each chapter also contains a separately executable example.</p>
<p>These experiments verify their stated mathematical models. They do not benchmark neural-network training or reproduce a robotics deployment. Change one assumption at a time and predict the result before running the calculation.</p>
<h2>Explore three consequential quantities</h2>
<section aria-labelledby="reliability-title"><h3 id="reliability-title">Long tasks multiply conditional reliability</h3>
<p>Each stage has the displayed success probability conditional on all prior stages succeeding. The completion probability is the product of these conditional probabilities; independence is not assumed.</p>
<label>Stage success probability <input id="stage-probability" type="number" min="0" max="1" step="0.01" value="0.95"></label>
<label>Required stages <input id="stage-count" type="number" min="1" max="100" step="1" value="10"></label>
<p id="reliability-result" role="status" aria-live="polite"></p></section>
<section aria-labelledby="regret-title"><h3 id="regret-title">Fixed exploration has an ongoing cost</h3>
<p>Assume two actions, a known best action and uniform random exploration. The expected regret per round is exploration probability times half the reward gap.</p>
<label>Exploration probability <input id="exploration-probability" type="number" min="0" max="1" step="0.01" value="0.10"></label>
<label>Reward gap <input id="reward-gap" type="number" min="0" max="1" step="0.05" value="0.30"></label>
<p id="regret-result" role="status" aria-live="polite"></p></section>
<section aria-labelledby="duration-title"><h3 id="duration-title">Skill duration changes discounting</h3>
<p>A skill earns no intermediate reward and leads to a state of value one. Its high-level continuation value discounts by the number of primitive steps.</p>
<label>Primitive discount <input id="primitive-discount" type="number" min="0" max="1" step="0.01" value="0.90"></label>
<label>Skill duration <input id="skill-duration" type="number" min="1" max="100" step="1" value="2"></label>
<p id="duration-result" role="status" aria-live="polite"></p></section>
<h2>Where to look for each experiment</h2>
<table><thead><tr><th>Chapters</th><th>What is checked</th></tr></thead><tbody>
<tr><td>1–2</td><td>Sequential return, absorbing imitation error and multimodal action predictions.</td></tr>
<tr><td>3–5</td><td>Exact score-function gradients, baseline variance, return targets, GAE, clipping and importance weighting.</td></tr>
<tr><td>6–9</td><td>Bellman targets, Double Q, expectiles, conservative penalties, preference likelihood and DPO margins.</td></tr>
<tr><td>10–13</td><td>Success at K, progress rewards, group normalization, planning gradients, goal termination and task posteriors.</td></tr>
<tr><td>14–16</td><td>Confidence indices, information penalties, skill duration, interface reliability, reset accounting and recovery costs.</td></tr>
<tr><td>17–19</td><td>Chapter-local simulation/adaptation calculations, exact grid values and research-pilot selection.</td></tr>
</tbody></table>
<p>See <a href="reader-validation.json">reader checks</a> and <a href="numerical-validation.json">numerical execution evidence</a> for the recorded validation scope. A passing finite example does not establish a theorem beyond its assumptions.</p>
<script>
(() => {
  const number = id => Number(document.getElementById(id).value);
  const validProbability = x => Number.isFinite(x) && x >= 0 && x <= 1;
  const validCount = x => Number.isInteger(x) && x >= 1 && x <= 100;
  function refresh() {
    const p = number('stage-probability'), n = number('stage-count');
    document.getElementById('reliability-result').textContent =
      validProbability(p) && validCount(n)
      ? 'Clean completion probability: ' + (100 * p ** n).toFixed(3) + '%'
      : 'Use a probability from zero to one and 1–100 integer stages.';
    const e = number('exploration-probability'), gap = number('reward-gap');
    document.getElementById('regret-result').textContent =
      validProbability(e) && validProbability(gap)
      ? 'Expected regret per round: ' + (e * gap / 2).toFixed(5)
      : 'Use probabilities and reward gaps from zero to one.';
    const g = number('primitive-discount'), d = number('skill-duration');
    document.getElementById('duration-result').textContent =
      validProbability(g) && validCount(d)
      ? 'Continuation value: ' + (g ** d).toFixed(6)
      : 'Use a discount from zero to one and 1–100 integer steps.';
  }
  document.querySelectorAll('input[type="number"]').forEach(
    input => input.addEventListener('input', refresh));
  refresh();
})();
</script>
