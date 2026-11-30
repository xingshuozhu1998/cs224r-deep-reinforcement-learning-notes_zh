# Stanford CS224R — Deep Reinforcement Learning，2025 年春季

本书是依据 Stanford Online 课程录像和文字稿独立编写的学习读本。课程和录像由 Stanford 制作，扩展讲解、推导、示例、习题及验证材料由原书作者独立编写。

[阅读中文教材](https://xingshuozhu1998.github.io/cs224r-deep-reinforcement-learning-notes_zh/) · [az9713 英文原版仓库](https://github.com/az9713/cs224r-deep-reinforcement-learning-notes)

[在线阅读英文原书](https://az9713.github.io/cs224r-deep-reinforcement-learning-notes/) · [英文原书的来源与时间戳对照表](https://az9713.github.io/cs224r-deep-reinforcement-learning-notes/source-map.html) · [英文原书的一手参考文献](https://az9713.github.io/cs224r-deep-reinforcement-learning-notes/references.html)
[课程官网](https://cs224r.stanford.edu/) · [原始 YouTube 播放列表](https://www.youtube.com/playlist?list=PLoROMvodv4rPwxE0ONYRa_itZFdaKCylL)

英文原版共 19 章，正文约 67,000 个英文单词，含 114 道附解答的习题和 19 个可执行的章内示例。内容涵盖 imitation learning、policy gradient、actor–critic、Q-learning、offline RL、preference、reasoning、planning、multitask learning、meta-RL、exploration、hierarchy 和 robot learning。各章主要小节均链接到相关的课堂录像时间点。

![英文原版阅读界面预览](assets/preview.png)

## 在线阅读各讲

| 讲次 | 英文原书章节 | Stanford 课程录像 |
|---:|---|---|
| 1 | [学习行为：state、trajectory 与决策后果](https://az9713.github.io/cs224r-deep-reinforcement-learning-notes/lecture-01-sequential-decisions.html) | [YouTube 录像](https://www.youtube.com/watch?v=EvHRQhMX7_w) |
| 2 | [Imitation learning：怎样匹配 action 并保留不同的行为模式](https://az9713.github.io/cs224r-deep-reinforcement-learning-notes/lecture-02-imitation-learning.html) | [YouTube 录像](https://www.youtube.com/watch?v=WxRDyObrm_M) |
| 3 | [Policy gradient：根据采样得到的后果改进决策](https://az9713.github.io/cs224r-deep-reinforcement-learning-notes/lecture-03-policy-gradients.html) | [YouTube 录像](https://www.youtube.com/watch?v=KCAOXd4IO9o) |
| 4 | [Actor–critic learning：通过预测后果进行 credit assignment](https://az9713.github.io/cs224r-deep-reinforcement-learning-notes/lecture-04-actor-critic.html) | [YouTube 录像](https://www.youtube.com/watch?v=oejFZShW9hU) |
| 5 | [PPO 与 replay：从已收集的经验中学习更多](https://az9713.github.io/cs224r-deep-reinforcement-learning-notes/lecture-05-ppo-and-replay.html) | [YouTube 录像](https://www.youtube.com/watch?v=cRGKc-nAWho) |
| 6 | [Q-learning：根据未来 reward 的估计选择 action](https://az9713.github.io/cs224r-deep-reinforcement-learning-notes/lecture-06-q-learning.html) | [YouTube 录像](https://www.youtube.com/watch?v=-7kv6jf0isQ) |
| 7 | [Offline reinforcement learning：在数据覆盖范围内改进 policy](https://az9713.github.io/cs224r-deep-reinforcement-learning-notes/lecture-07-offline-learning.html) | [YouTube 录像](https://www.youtube.com/watch?v=lRDaXnPIzks) |
| 8 | [Reward learning：明确期望的结果，再检验优化会找到什么](https://az9713.github.io/cs224r-deep-reinforcement-learning-notes/lecture-08-learning-rewards.html) | [YouTube 录像](https://www.youtube.com/watch?v=PDIxDhA9Z6Y) |
| 9 | [Direct preference optimization：通过隐含的 reward 学习 policy](https://az9713.github.io/cs224r-deep-reinforcement-learning-notes/lecture-09-direct-preference-optimization.html) | [YouTube 录像](https://www.youtube.com/watch?v=XKLGuwvSKvI) |
| 10 | [用于 reasoning 的 reinforcement learning：奖励进展，检验结果](https://az9713.github.io/cs224r-deep-reinforcement-learning-notes/lecture-10-reinforcement-learning-for-reasoning.html) | [YouTube 录像](https://www.youtube.com/watch?v=O2VpNnwB4lM) |
| 11 | [Model-based planning：预测多个 action 的后果，执行一步再观测](https://az9713.github.io/cs224r-deep-reinforcement-learning-notes/lecture-11-model-based-planning.html) | [YouTube 录像](https://www.youtube.com/watch?v=PvqyGnOirgA) |
| 12 | [Multitask 与 goal-conditioned learning：复用经验时保留实际发生的转移](https://az9713.github.io/cs224r-deep-reinforcement-learning-notes/lecture-12-multitask-and-goal-conditioned-learning.html) | [YouTube 录像](https://www.youtube.com/watch?v=qNdsI_4AQJw) |
| 13 | [Meta-reinforcement learning：学习如何推断、探索和适应](https://az9713.github.io/cs224r-deep-reinforcement-learning-notes/lecture-13-meta-reinforcement-learning.html) | [YouTube 录像](https://www.youtube.com/watch?v=wSiyEpvoGkA) |
| 14 | [Exploration：用 action 获取与决策有关的信息](https://az9713.github.io/cs224r-deep-reinforcement-learning-notes/lecture-14-exploration.html) | [YouTube 录像](https://www.youtube.com/watch?v=4tlSKdi8teU) |
| 15 | [Hierarchical control：组合 skill 时如何保持任务目标](https://az9713.github.io/cs224r-deep-reinforcement-learning-notes/lecture-15-hierarchical-control.html) | [YouTube 录像](https://www.youtube.com/watch?v=iKWYLSVAtfM) |
| 16 | [Autonomous learning：谁来重置环境？](https://az9713.github.io/cs224r-deep-reinforcement-learning-notes/lecture-16-autonomous-learning.html) | [YouTube 录像](https://www.youtube.com/watch?v=rbaWQQLrzl0) |
| 17 | [利用 adaptation 与 privileged learning 提升机器人智能](https://az9713.github.io/cs224r-deep-reinforcement-learning-notes/lecture-17-advancing-robot-intelligence.html) | [YouTube 录像](https://www.youtube.com/watch?v=Hp1WBWghrak) |
| 18 | [Q-learning：从 Bellman equation 到稳定的 function approximation](https://az9713.github.io/cs224r-deep-reinforcement-learning-notes/lecture-18-q-learning-tutorial.html) | [YouTube 录像](https://www.youtube.com/watch?v=07MQNMcxhZU) |
| 19 | [Deep RL 前沿与如何降低研究风险](https://az9713.github.io/cs224r-deep-reinforcement-learning-notes/lecture-19-frontiers-and-research.html) | [YouTube 录像](https://www.youtube.com/watch?v=FacJ_1tTSx4) |

## 本书怎样扩展课堂内容

章节的主题顺序和时间戳取自课程录像。本书补充了形式化推导、原创有限模型、可执行的诊断示例、基于原始研究的拓展，以及每章六道附完整解答的习题。来源对照表和各章元数据标明了哪些内容来自课堂、哪些取自研究文献、哪些用于原创教学。

时间戳用于找到课堂上对相关问题的讨论。同一小节的推导、示例、勘误和研究拓展可能由编者补充。研究结论均标注对应的一手来源。

## 验证记录

下方链接、各章元数据和页面中的原版内容摘要均随英文原书保留，记录的是英文版本的核查情况。

原版验证记录显示，19 个章内嵌入的程序和全书 43 组数值测试均已通过。桌面和手机视口下的离线检查覆盖 MathJax（数学公式排版工具）、导航、搜索、阅读设置、本地链接、时间戳和交互实验。

- [原版完成记录](completion.json)
- [原版编辑核查记录](editorial-validation.json)
- [原版数值验证记录](numerical-validation.json)
- [原版阅读功能验证记录](reader-validation.json)
- [原版交互验证记录](interactive-validation.json)

这些检查覆盖有限示例、页面呈现与来源对应关系。大规模神经网络训练或硬件 benchmark 的复现、对所有论断的形式验证，以及部署系统的安全认证，均超出上述检查的范围。

## 署名与资料范围

本书是独立的教学项目。Stanford 未正式出版或背书。课程名称、录像与所引研究的权利归各自创作者。书中提供录像链接，仓库不存储录像副本。

原版作者按顺序完整审阅了本地生成的机器文字稿，并依据可获取的官方幻灯片和一手参考文献核对了技术论断。自动语音识别可能有误。提取文字也无法代替对每页幻灯片和每个演示的逐一目视核查。仓库未收录原始录像、文字稿、下载的幻灯片、采集日志和私有工作文件。

## 本地阅读

下载仓库的 ZIP 压缩包，解压后打开 `index.html`。HTML、CSS、JavaScript 和数学公式排版均可离线使用。课程录像和文献链接需要联网。

数值检查的命令见仓库中的验证记录和 Python 辅助程序。示例的目标是帮助理解给定假设下的方法，应用于生产环境前需另行设计与验证。

GitHub Pages 从仓库根目录的静态文件发布本站。`.nojekyll` 保留静态资源的原有组织方式。随仓库分发的 MathJax 使用 `assets/mathjax-LICENSE` 中的许可证。

英文原版编写于 2026 年 9 月 26 日。
