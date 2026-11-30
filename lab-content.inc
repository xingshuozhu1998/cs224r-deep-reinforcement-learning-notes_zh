<h1>数值实验</h1>
<p>本书特意选用可以逐项核对的小规模例子。 <a href="numerical_lab.py">仅依赖 Python 标准库的实验程序</a> 通过精确的恒等式和有限反例，检验 policy gradient、value learning、preference、planning、adaptation 和真实环境部署中的问题。请在本目录运行 <code>python numerical_lab.py</code> 。各章还附有可单独运行的示例。</p>
<p>实验验证的是各自给定的数学模型。神经网络训练的 benchmark 和机器人系统的部署复现超出了这些实验的范围。每次改变一个假设，在计算前先预测结果。</p>
<h2>动手考察三个影响结果的量</h2>
<section aria-labelledby="reliability-title"><h3 id="reliability-title">长程任务的成功率由各阶段的条件成功率相乘得到</h3>
<p>这里的阶段成功率以此前各阶段全部成功为条件。将这些条件概率相乘，就得到整个任务的成功率，无需假设各阶段独立。</p>
<label>阶段成功率 <input id="stage-probability" type="number" min="0" max="1" step="0.01" value="0.95"></label>
<label>所需阶段数 <input id="stage-count" type="number" min="1" max="100" step="1" value="10"></label>
<p id="reliability-result" role="status" aria-live="polite"></p></section>
<section aria-labelledby="regret-title"><h3 id="regret-title">固定 exploration 概率会持续产生代价</h3>
<p>假设有两个 action，已知哪个最优，exploration 时按均匀分布随机选择。每轮的 expected regret（期望遗憾）等于 exploration 概率乘以 reward gap 的一半。</p>
<label>Exploration 概率 <input id="exploration-probability" type="number" min="0" max="1" step="0.01" value="0.10"></label>
<label>Reward gap <input id="reward-gap" type="number" min="0" max="1" step="0.05" value="0.30"></label>
<p id="regret-result" role="status" aria-live="polite"></p></section>
<section aria-labelledby="duration-title"><h3 id="duration-title">Skill 持续时间如何改变 discounting</h3>
<p>一个 skill 在执行中途没有 reward，结束时到达 value 为 1 的 state。计算高层的 continuation value 时，应按实际经过的 primitive step 数进行折扣。</p>
<label>每个 primitive step 的 discount factor <input id="primitive-discount" type="number" min="0" max="1" step="0.01" value="0.90"></label>
<label>Skill 持续步数 <input id="skill-duration" type="number" min="1" max="100" step="1" value="2"></label>
<p id="duration-result" role="status" aria-live="polite"></p></section>
<h2>各项实验对应的章节</h2>
<table><thead><tr><th>章节</th><th>检验的内容</th></tr></thead><tbody>
<tr><td>1–2</td><td>序贯决策中的 return、进入吸收状态的 imitation error，以及 multimodal action prediction。</td></tr>
<tr><td>3–5</td><td>精确的 score-function gradient、baseline 的方差、return target、GAE、clipping 和 importance weighting。</td></tr>
<tr><td>6–9</td><td>Bellman target、Double Q、expectile、保守惩罚项、preference likelihood 和 DPO margin。</td></tr>
<tr><td>10–13</td><td>K 次尝试的成功率、progress reward、group normalization、planning gradient、目标终止条件和 task posterior。</td></tr>
<tr><td>14–16</td><td>置信指数、信息惩罚项、skill 持续时间、接口可靠性、重置开销核算与恢复成本。</td></tr>
<tr><td>17–19</td><td>各章的 simulation 和 adaptation 计算、网格中各状态的精确 value，以及如何选择研究预实验。</td></tr>
</tbody></table>
<p>原版的 <a href="reader-validation.json">阅读功能检查</a> 和 <a href="numerical-validation.json">数值运行记录</a> 列出了验证范围。有限示例通过检查，其结论仍受模型假设限制。</p>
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
