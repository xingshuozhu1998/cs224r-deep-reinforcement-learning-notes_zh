"""Original CS224R teaching experiments; standard library only.

Run ``python numerical_lab.py`` for numerical checks and JSON results.
These finite examples check equations, not neural-network performance.
Functions have no external effects. Invalid domains raise ValueError.
"""

import itertools
import json
import math
import unittest


def probability(value, name="probability"):
    """Return a finite probability, rejecting booleans and invalid inputs."""
    if isinstance(value, bool) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must lie in [0, 1]")
    return value


def horizon(value):
    """Validate a finite nonnegative integer number of decisions."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("horizon must be a nonnegative integer")
    return value


def task_posterior(prior, likelihood):
    """Finite Bayesian update; reject observations impossible under the prior."""
    if not prior or len(prior) != len(likelihood):
        raise ValueError('matching nonempty vectors required')
    for x in list(prior)+list(likelihood):
        probability(x)
    if not math.isclose(sum(prior), 1):
        raise ValueError('prior must sum to one')
    weights = [p*l for p, l in zip(prior, likelihood)]
    normalizer = sum(weights)
    if normalizer <= 0:
        raise ValueError('observation has zero prior probability')
    return [w/normalizer for w in weights]


def goal_transition_target(next_state, goal, next_value, discount=0.9,
                           tolerance=0.0, terminate_on_success=True):
    """Sparse -1/0 successor-goal reward with explicitly recomputed terminal."""
    probability(discount)
    if not all(math.isfinite(x) for x in (next_state, goal, next_value, tolerance)):
        raise ValueError('finite scalar inputs required')
    if tolerance < 0 or not isinstance(terminate_on_success, bool):
        raise ValueError('invalid tolerance or terminal convention')
    success = abs(next_state-goal) <= tolerance
    reward = 0.0 if success else -1.0
    terminal = success and terminate_on_success
    return reward, terminal, reward+(0 if terminal else discount*next_value)


def quadratic_plan(actions, state=0.0, target=1.0, effort=0.1):
    """Terminal squared error plus effort; exact gradient for x'=x+a."""
    if not actions or any(not math.isfinite(a) for a in actions):
        raise ValueError('nonempty finite action sequence required')
    if not all(math.isfinite(x) for x in (state, target, effort)) or effort < 0:
        raise ValueError('finite state/target and nonnegative effort required')
    error = state+sum(actions)-target
    cost = error**2+effort*sum(a*a for a in actions)
    gradient = [2*error+2*effort*a for a in actions]
    return cost, gradient


def elite_fit(samples, scores, count):
    """One scalar CEM fit, maximizing scores; returns MLE mean/variance."""
    if not samples or len(samples) != len(scores):
        raise ValueError('matching nonempty samples and scores required')
    if any(not math.isfinite(x) for x in list(samples)+list(scores)):
        raise ValueError('finite samples and scores required')
    horizon(count)
    if not 1 <= count <= len(samples):
        raise ValueError('elite count out of range')
    selected = sorted(range(len(samples)), key=lambda i: scores[i],
                      reverse=True)[:count]
    elite = [samples[i] for i in selected]
    mean = sum(elite)/count
    variance = sum((x-mean)**2 for x in elite)/count
    return mean, variance


def success_at_k(p, k):
    """Independent-sample success coverage; not a learned selector's accuracy."""
    probability(p)
    horizon(k)
    return 1 - (1-p)**k


def prefix_progress(values):
    """Success-probability differences, including terminal outcome convention."""
    if len(values) < 2:
        raise ValueError('at least two prefix values required')
    for value in values:
        probability(value)
    return [b-a for a, b in zip(values, values[1:])]


def group_advantages(rewards):
    """Population-standardized group rewards; constant group gives zeros."""
    if not rewards or any(not math.isfinite(x) for x in rewards):
        raise ValueError('nonempty finite rewards required')
    mean = sum(rewards)/len(rewards)
    variance = sum((r-mean)**2 for r in rewards)/len(rewards)
    if variance == 0:
        return [0.0]*len(rewards)
    return [(r-mean)/math.sqrt(variance) for r in rewards]


def dpo_pair(log_winner, log_loser, ref_winner, ref_loser, beta):
    """Return DPO margin, loss and derivative with respect to margin.

    Four log probabilities are finite and nonpositive. Reference is fixed.
    This scalar interface does not test a model's token masking or training.
    """
    logs = (log_winner, log_loser, ref_winner, ref_loser)
    if any(not math.isfinite(x) or x > 0 for x in logs):
        raise ValueError('finite log probabilities at most zero required')
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError('beta must be finite and positive')
    margin = beta*((log_winner-ref_winner)-(log_loser-ref_loser))
    loss, derivative = preference_loss(margin)
    return margin, loss, derivative


def preference_loss(gap):
    """Stable negative log sigmoid and derivative for a preferred score gap."""
    if not math.isfinite(gap):
        raise ValueError('score gap must be finite')
    loss = max(0, -gap) + math.log1p(math.exp(-abs(gap)))
    return loss, -sigmoid(-gap)


def source_classifier(positive_density, negative_density, prior=.5):
    """Optimal source posterior; densities need not be probabilities."""
    probability(prior, 'class prior')
    if prior in (0, 1):
        raise ValueError('both classes must have positive prior')
    densities = (positive_density, negative_density)
    if any(not math.isfinite(x) or x < 0 for x in densities):
        raise ValueError('densities must be finite and nonnegative')
    u, v = prior*positive_density, (1-prior)*negative_density
    if u+v == 0:
        raise ValueError('posterior undefined outside both supports')
    return u/(u+v)


def cql_penalty(values, behavior, strength=1, temperature=1):
    """Finite-action CQL relative penalty and gradient, stable log-sum-exp."""
    if not values or len(values) != len(behavior):
        raise ValueError('nonempty matching action arrays required')
    if not all(map(math.isfinite, values)):
        raise ValueError('values must be finite')
    if not math.isfinite(strength) or strength < 0:
        raise ValueError('strength must be finite and nonnegative')
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('temperature must be positive and finite')
    for p in behavior:
        probability(p)
    if not math.isclose(sum(behavior), 1, abs_tol=1e-12):
        raise ValueError('behavior must sum to one')
    peak = max(values)
    weights = [math.exp((q-peak)/temperature) for q in values]
    total = sum(weights)
    # Center both terms to avoid cancellation of a large common offset.
    penalty = strength*(temperature*math.log(total) -
                        sum(p*(q-peak) for p, q in zip(behavior, values)))
    gradient = [strength*(w/total-p) for w, p in zip(weights, behavior)]
    return penalty, gradient


def dqn_target(reward, discount, terminal, online, target, double=False):
    """One-step target; double mode selects online and evaluates target.

    Arrays are finite, nonempty and share action order. Ties select the first
    maximizing action. A true terminal transition suppresses the bootstrap.
    """
    probability(discount, 'discount')
    if not isinstance(terminal, bool) or not isinstance(double, bool):
        raise ValueError('terminal and double must be booleans')
    if not math.isfinite(reward):
        raise ValueError('reward must be finite')
    if not online or len(online) != len(target):
        raise ValueError('action arrays must be nonempty and have equal size')
    if any(not math.isfinite(x) for x in (*online, *target)):
        raise ValueError('action estimates must be finite')
    if terminal:
        return reward
    value = (target[max(range(len(online)), key=online.__getitem__)]
             if double else max(target))
    return reward + discount * value


def sigmoid(logit):
    """Stable probability of action one for a finite Bernoulli logit."""
    if not math.isfinite(logit):
        raise ValueError("logit must be finite")
    if logit >= 0:
        return 1 / (1 + math.exp(-logit))
    exponential = math.exp(logit)
    return exponential / (1 + exponential)


def absorbing_imitation_cost(error, steps):
    """Expected failed steps if an independent error causes permanent failure.

    The first error and every subsequent step cost one. Before the error,
    each decision independently fails with probability ``error``.
    """
    probability(error)
    horizon(steps)
    return sum(1 - (1 - error) ** t for t in range(1, steps + 1))


def mean_action_diagnostic(actions, weights):
    """Weighted scalar action mean and squared loss at that mean.

    Inputs must be equal-length nonempty finite sequences; weights form
    a probability distribution. This diagnoses a regression objective,
    not whether the resulting action is safe in any environment.
    """
    if not actions or len(actions) != len(weights):
        raise ValueError("actions and weights must have equal positive length")
    if any(isinstance(a, bool) or not math.isfinite(a) for a in actions):
        raise ValueError("actions must be finite numbers")
    for weight in weights:
        probability(weight, "weight")
    if not math.isclose(sum(weights), 1, rel_tol=0, abs_tol=1e-12):
        raise ValueError("weights must sum to one")
    mean = sum(a * p for a, p in zip(actions, weights))
    loss = sum(p * (a - mean) ** 2 for a, p in zip(actions, weights))
    return {"mean": mean, "squared_loss": loss}


def coupled_action_diagnostic(joint):
    """Compare off-diagonal mass in a 2-by-2 joint and its marginals.

    The teaching model stipulates that the two diagonal combinations
    are feasible. The function cannot infer physical feasibility.
    """
    if len(joint) != 2 or any(len(row) != 2 for row in joint):
        raise ValueError("joint must be a 2-by-2 probability table")
    for row in joint:
        for value in row:
            probability(value, "joint probability")
    if not math.isclose(sum(map(sum, joint)), 1, rel_tol=0, abs_tol=1e-12):
        raise ValueError("joint probabilities must sum to one")
    rows = list(map(sum, joint))
    columns = [joint[0][i] + joint[1][i] for i in range(2)]
    return {"invalid_mass_independent":
            rows[0] * columns[1] + rows[1] * columns[0],
            "invalid_mass_joint": joint[0][1] + joint[1][0]}


def bellman(values, reward, transition, discount, policy=None):
    """One Bellman backup in a finite, fully observed, discounted MDP.

    reward[s][a] is expected immediate reward. transition[s][a][sp] is
    transition probability. policy[s][a] is an optional fixed policy;
    when omitted the backup maximizes across actions. Values are finite.
    """
    probability(discount, "discount")
    if discount == 1:
        raise ValueError("this discounted contraction model needs gamma < 1")
    n = len(values)
    if not n or len(reward) != n or len(transition) != n:
        raise ValueError("state dimensions must be equal and nonempty")
    if any(not math.isfinite(v) for v in values):
        raise ValueError("values must be finite")
    if policy is not None and len(policy) != n:
        raise ValueError("policy state dimension mismatch")
    result = []
    for s in range(n):
        if not reward[s] or len(reward[s]) != len(transition[s]):
            raise ValueError("action dimensions must match and be nonempty")
        action_values = []
        for a, immediate in enumerate(reward[s]):
            row = transition[s][a]
            if not math.isfinite(immediate) or len(row) != n:
                raise ValueError("invalid reward or transition dimension")
            for p in row:
                probability(p)
            if not math.isclose(sum(row), 1, abs_tol=1e-12):
                raise ValueError("each transition row must sum to one")
            action_values.append(immediate + discount * sum(
                p * v for p, v in zip(row, values)))
        if policy is None:
            result.append(max(action_values))
        else:
            row = policy[s]
            if len(row) != len(action_values):
                raise ValueError("policy action dimension mismatch")
            for p in row:
                probability(p)
            if not math.isclose(sum(row), 1, abs_tol=1e-12):
                raise ValueError("each policy row must sum to one")
            result.append(sum(p * q for p, q in zip(row, action_values)))
    return result


def bernoulli_gradient(logit, rewards=(0.0, 1.0), baseline=0.0):
    """Exact REINFORCE mean/variance in a one-state, one-decision task.

    Returns expectation, variance, analytic objective derivative. Baseline
    is action independent and held fixed when differentiating the policy.
    """
    if len(rewards) != 2 or not all(map(math.isfinite, rewards)):
        raise ValueError("two finite rewards required")
    if not math.isfinite(baseline):
        raise ValueError("baseline must be finite")
    p = sigmoid(logit)
    weights = (1 - p, p)
    estimates = [(-p) * (rewards[0] - baseline),
                 (1 - p) * (rewards[1] - baseline)]
    mean = sum(w * g for w, g in zip(weights, estimates))
    variance = sum(w * (g - mean) ** 2
                   for w, g in zip(weights, estimates))
    derivative = p * (1 - p) * (rewards[1] - rewards[0])
    return {"mean": mean, "variance": variance, "derivative": derivative}


def bernoulli_batch_gradient(logit, count, leave_one_out=False):
    """Enumerate self-centered or leave-one-out Bernoulli batch gradients.

    Reward equals the binary action. At most twelve independent samples
    are permitted because this diagnostic enumerates 2**count batches.
    A leave-one-out baseline requires at least two samples.
    """
    horizon(count)
    if not 1 <= count <= 12 or (leave_one_out and count < 2):
        raise ValueError("count must be 1..12, and >=2 for leave-one-out")
    p = sigmoid(logit)
    samples = []
    for actions in itertools.product((0, 1), repeat=count):
        mass = math.prod(p if a else 1-p for a in actions)
        total = sum(actions)
        contributions = []
        for action in actions:
            baseline = ((total-action)/(count-1) if leave_one_out
                        else total/count)
            contributions.append((action-p)*(action-baseline))
        samples.append((mass, sum(contributions)/count))
    mean = sum(mass * value for mass, value in samples)
    variance = sum(mass * (value-mean)**2 for mass, value in samples)
    return {'mean': mean, 'variance': variance}


def _episode_targets_contract(rewards, values, discount):
    """Validate one complete episode with terminal value exactly zero."""
    probability(discount, 'discount')
    if len(values) != len(rewards) + 1:
        raise ValueError('values need one entry beyond rewards')
    if any(isinstance(x, bool) or not math.isfinite(x)
           for x in list(rewards) + list(values)):
        raise ValueError('rewards and values must be finite numbers')
    if values[-1] != 0:
        raise ValueError('complete episode requires zero terminal value')


def return_targets(rewards, values, discount, steps):
    """Compute n-step targets, shortened at true episode termination."""
    _episode_targets_contract(rewards, values, discount)
    horizon(steps)
    if steps == 0:
        raise ValueError('steps must be positive')
    targets = []
    for start in range(len(rewards)):
        end = min(start + steps, len(rewards))
        observed = sum(discount ** (i-start) * rewards[i]
                       for i in range(start, end))
        targets.append(observed + discount ** (end-start) * values[end])
    return targets


def generalized_advantages(rewards, values, discount, trace):
    """Backward GAE recurrence on one complete episode; no network fitting."""
    _episode_targets_contract(rewards, values, discount)
    probability(trace, 'trace')
    advantages = [0.0] * len(rewards)
    future = 0.0
    for t in range(len(rewards)-1, -1, -1):
        residual = rewards[t] + discount * values[t+1] - values[t]
        future = residual + discount * trace * future
        advantages[t] = future
    return advantages


def ppo_contribution(ratio, advantage, clip_range):
    """One PPO maximization contribution; does not constrain actual ratios."""
    if any(isinstance(x, bool) or not math.isfinite(x)
           for x in (ratio, advantage, clip_range)):
        raise ValueError('inputs must be finite numbers')
    if ratio < 0 or not 0 < clip_range < 1:
        raise ValueError('ratio must be nonnegative, clipping range in (0,1)')
    clipped = min(1+clip_range, max(1-clip_range, ratio))
    return min(ratio*advantage, clipped*advantage)


def importance_expectation(target, behavior, outcome):
    """Enumerate exact importance weighting, requiring target support."""
    if not target or not (len(target) == len(behavior) == len(outcome)):
        raise ValueError("nonempty equal dimensions required")
    for distribution in (target, behavior):
        for p in distribution:
            probability(p)
        if not math.isclose(sum(distribution), 1, abs_tol=1e-12):
            raise ValueError("distribution must sum to one")
    total = 0.0
    for p, q, value in zip(target, behavior, outcome):
        if not math.isfinite(value):
            raise ValueError("outcomes must be finite")
        if p > 0 and q == 0:
            raise ValueError("behavior lacks target support")
        if q > 0:
            total += q * (p / q) * value
    return total


def expectile(values, tau, tolerance=1e-12):
    """Empirical expectile via the monotone first-order condition."""
    probability(tau)
    if tau in (0, 1) or not values:
        raise ValueError("nonempty values and 0 < tau < 1 required")
    if not all(map(math.isfinite, values)) or tolerance <= 0:
        raise ValueError("finite values and positive tolerance required")
    low, high = min(values), max(values)
    for _ in range(200):
        middle = (low + high) / 2
        residual = sum((tau if v >= middle else 1 - tau) * (v - middle)
                       for v in values)
        if high - low <= tolerance:
            return middle
        if residual > 0:
            low = middle
        else:
            high = middle
    raise RuntimeError("expectile failed to reach requested precision")


def regularized_policy(reward, reference, beta):
    """Exact finite-action optimum of E[r] - beta KL(pi || reference).

    The reference must be strictly positive. The implementation subtracts
    the largest log weight to avoid overflow. Output is a probability list.
    """
    if not reward or len(reward) != len(reference):
        raise ValueError("nonempty equal dimensions required")
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("beta must be positive and finite")
    if not all(map(math.isfinite, reward)):
        raise ValueError("rewards must be finite")
    for p in reference:
        probability(p)
        if p == 0:
            raise ValueError("reference must have full support")
    if not math.isclose(sum(reference), 1, abs_tol=1e-12):
        raise ValueError("reference must sum to one")
    logits = [math.log(p) + r / beta for p, r in zip(reference, reward)]
    maximum = max(logits)
    weights = [math.exp(x - maximum) for x in logits]
    normalizer = sum(weights)
    return [w / normalizer for w in weights]


def model_mismatch_bound(error, steps):
    """Union bound on any transition mismatch, not a return-error claim."""
    return min(1, probability(error) * horizon(steps))


def warehouse_return(choice, steps, discount=1.0, grasp=0.8, place=0.9):
    """Forward occupancy evaluation of once-only delivery reward.

    State order is unheld, held, delivered. The policy grasps with
    probability choice when unheld and always places when held. The
    transition probabilities grasp/place apply only to those actions.
    Inputs are finite probabilities and a nonnegative integer horizon.
    Returns discounted expected reward; has no external effects.
    """
    for value in (choice, discount, grasp, place):
        probability(value)
    horizon(steps)
    unheld, held = 1.0, 0.0
    total = 0.0
    for t in range(steps):
        newly_held = unheld * choice * grasp
        delivered = held * place
        total += discount ** t * delivered
        unheld, held = unheld - newly_held, held + newly_held - delivered
    return total


def warehouse_backward(choice, steps, discount=1.0, grasp=0.8, place=0.9):
    """Backward finite-horizon Bellman evaluation of the warehouse policy."""
    for value in (choice, discount, grasp, place):
        probability(value)
    horizon(steps)
    value_unheld, value_held = 0.0, 0.0
    progress = choice * grasp
    for _ in range(steps):
        value_unheld, value_held = (
            discount * (progress * value_held +
                        (1 - progress) * value_unheld),
            place + discount * (1 - place) * value_held)
    return value_unheld


class LabTests(unittest.TestCase):
    def test_exploration_confidence_and_regret(self):
        scores = [0.8 + math.sqrt(2 * math.log(104) / 100),
                  0.5 + math.sqrt(2 * math.log(104) / 4)]
        self.assertGreater(scores[1], scores[0])
        self.assertAlmostEqual(20 * (0.8 - 0.5), 6)
        self.assertLess(100 * 0.8 - 84, 0)
        self.assertAlmostEqual(0.12 / 3 * (0.3 + 0.6), 0.036)

    def test_gaussian_information_penalty(self):
        def kl(mean, variance):
            return (mean ** 2 + variance - 1 - math.log(variance)) / 2
        self.assertEqual(kl(0, 1), 0)
        self.assertEqual(kl(2, 1), 2)
        self.assertGreater(kl(0, 0.25), 0)
        self.assertAlmostEqual(kl(2, 1) - kl(1, 1), 1.5)
        errors = [0.8, 0.2, 0.5, 0.1]
        progress = [a - b for a, b in zip(errors, errors[1:])]
        self.assertLess(progress[1], 0)
        self.assertAlmostEqual(sum(progress) - 0.15, 0.55)

    def test_hierarchical_duration_discount(self):
        gamma = 0.9
        target = sum(gamma ** i * r for i, r in enumerate([0, 2]))
        self.assertAlmostEqual(target, 1.8)
        self.assertAlmostEqual(target + gamma ** 2 * 5, 5.85)
        self.assertNotAlmostEqual(target + gamma * 5, 5.85)
        self.assertAlmostEqual(1 + 0.8 ** 2 * 2 + 0.8 ** 3 * 4, 4.328)

    def test_skill_handoff_and_reliability(self):
        self.assertAlmostEqual(math.prod([0.95, 0.6, 0.9]), 0.513)
        self.assertAlmostEqual(math.prod([0.95, 0.9, 0.9]), 0.7695)
        self.assertLess(0.95 ** 10, 0.6)
        self.assertAlmostEqual((0.9 ** 0.1) ** 10, 0.9)

    def test_autonomy_finite_lifetime_crossover(self):
        self.assertLess((200 - 100) / 200, 0.8)
        self.assertEqual((500 - 100) / 500, 0.8)
        self.assertGreater((1000 - 100) / 1000, 0.8)
        self.assertAlmostEqual(source_classifier(1 / 3, 1), 0.25)
        self.assertEqual(source_classifier(1 / 3, 1 / 3), 0.5)

    def test_recovery_cost_and_absorbing_failure(self):
        self.assertLess(2 + 1 / 0.9, 1 / 0.1)
        self.assertLess(3 + 1 / 0.8, 2 / 0.2)
        self.assertAlmostEqual((1 - 0.001) ** 1000, 0.36769542477096373)
        self.assertEqual(800 * (15 + 45), 48000)
        self.assertEqual(800 * (15 + 30) + 40 * 45, 37800)
    """Independent small-case checks and assumption-violation checks."""

    def test_action_mean_against_objective(self):
        for actions, weights, mean, loss in (
                ([-2, 2], [0.5, 0.5], 0, 4),
                ([-3, 1], [0.25, 0.75], 0, 3),
                ([7], [1], 7, 0)):
            result = mean_action_diagnostic(actions, weights)
            self.assertAlmostEqual(result['mean'], mean)
            self.assertAlmostEqual(result['squared_loss'], loss)
            for displacement in (-2, -0.1, 0, 0.4, 3):
                candidate = mean + displacement
                objective = sum(p * (a - candidate) ** 2
                                for a, p in zip(actions, weights))
                self.assertAlmostEqual(objective, loss + displacement ** 2)

    def test_joint_action_against_enumeration(self):
        for mass in (0, 0.2, 0.5, 0.8, 1):
            table = [[mass, 0], [0, 1 - mass]]
            result = coupled_action_diagnostic(table)
            independent = sum((mass if i == 0 else 1 - mass) *
                              (mass if j == 0 else 1 - mass)
                              for i, j in itertools.product((0, 1), repeat=2)
                              if i != j)
            self.assertAlmostEqual(result['invalid_mass_independent'],
                                   independent)
            self.assertEqual(result['invalid_mass_joint'], 0)
        result = coupled_action_diagnostic([[0.1, 0.2], [0.3, 0.4]])
        self.assertAlmostEqual(result['invalid_mass_joint'], 0.5)
        self.assertAlmostEqual(result['invalid_mass_independent'], 0.46)

    def test_action_diagnostics_invalid_domains(self):
        for actions, weights in (([], []), ([1], [0.5]), ([1], [1, 0]),
                                 ([float('nan')], [1]), ([True], [1]),
                                 ([1, 2], [-1, 2])):
            with self.assertRaises(ValueError):
                mean_action_diagnostic(actions, weights)
        for joint in ([], [[1]], [[0, 0], [0, 0]],
                      [[float('inf'), 0], [0, 1]], [[-0.1, 0], [0, 1.1]]):
            with self.assertRaises(ValueError):
                coupled_action_diagnostic(joint)

    def test_warehouse_exact_and_boundary_cases(self):
        cases = [(0.75, 2, 1, 0.8, 0.9, 0.54),
                 (0.75, 3, 1, 0.8, 0.9, 0.81),
                 (0.75, 3, 0.5, 0.8, 0.9, 0.3375),
                 (0.5, 3, 0.9, 0.6, 0.8, 0.39096),
                 (1, 2, 1, 1, 1, 1), (1, 20, 1, 1, 1, 1),
                 (1, 0, 1, 1, 1, 0), (1, 1, 1, 1, 1, 0),
                 (0, 20, 1, 1, 1, 0), (1, 20, 1, 0, 1, 0),
                 (1, 20, 1, 1, 0, 0), (1, 20, 0, 1, 1, 0)]
        for q, t, gamma, grasp, place, expected in cases:
            for evaluate in (warehouse_return, warehouse_backward):
                self.assertAlmostEqual(evaluate(q, t, gamma, grasp, place),
                                       expected)

    def test_warehouse_against_trajectory_enumeration(self):
        # Enumerate distinct action and outcome branches without collapsing
        # failed grasps and waits into one transition probability.
        for q, grasp, place, gamma in itertools.product(
                (0.2, 0.7), (0.4, 0.9), (0.3, 1.0), (0.5, 1.0)):
            paths = [("U", 1.0, 0.0)]
            for t in range(4):
                extended = []
                for state, mass, reward in paths:
                    outcomes = ([("U", 1 - q, 0),
                                 ("U", q * (1 - grasp), 0),
                                 ("H", q * grasp, 0)] if state == "U" else
                                [("H", 1 - place, 0), ("D", place, 1)]
                                if state == "H" else [("D", 1, 0)])
                    for following, chance, immediate in outcomes:
                        extended.append((following, mass * chance,
                                         reward + gamma ** t * immediate))
                paths = extended
            expected = sum(mass * reward for _, mass, reward in paths)
            self.assertAlmostEqual(sum(mass for _, mass, _ in paths), 1)
            self.assertAlmostEqual(
                warehouse_return(q, 4, gamma, grasp, place), expected)
            self.assertAlmostEqual(
                warehouse_backward(q, 4, gamma, grasp, place), expected)

    def test_warehouse_rejects_invalid_domains(self):
        for evaluate in (warehouse_return, warehouse_backward):
            for q in (-0.1, 1.1, float('nan'), True):
                with self.assertRaises(ValueError):
                    evaluate(q, 2)
            for steps in (-1, 1.5, True):
                with self.assertRaises(ValueError):
                    evaluate(0.5, steps)

    def test_imitation_by_enumeration(self):
        for p in (0, 0.1, 0.5, 1):
            exact = 0
            for bits in itertools.product((0, 1), repeat=4):
                mass = math.prod(p if bit else 1 - p for bit in bits)
                failed = 4 - bits.index(1) if 1 in bits else 0
                exact += mass * failed
            self.assertAlmostEqual(absorbing_imitation_cost(p, 4), exact)
        self.assertEqual(absorbing_imitation_cost(0.5, 0), 0)

    def test_bellman_known_solution_and_contraction(self):
        rewards = [[1, 0], [2, 0]]
        transitions = [[[1, 0], [0, 1]], [[0, 1], [1, 0]]]
        optimal = [18, 20]
        self.assertEqual(bellman(optimal, rewards, transitions, 0.9), optimal)
        for a, b in (([0, 0], [3, -4]), ([50, -10], [-5, 7])):
            ta = bellman(a, rewards, transitions, 0.9)
            tb = bellman(b, rewards, transitions, 0.9)
            lhs = max(abs(x - y) for x, y in zip(ta, tb))
            rhs = 0.9 * max(abs(x - y) for x, y in zip(a, b))
            self.assertLessEqual(lhs, rhs + 1e-12)
        self.assertEqual(bellman([99, -5], rewards, transitions, 0), [1, 2])

    def test_gradient_finite_difference_and_baseline(self):
        for logit in (-3, 0, 2):
            p = sigmoid(logit)
            delta = 1e-5
            difference = (sigmoid(logit + delta) -
                          sigmoid(logit - delta)) / (2 * delta)
            for baseline in (0, p, 1 - p, 20):
                result = bernoulli_gradient(logit, baseline=baseline)
                self.assertAlmostEqual(result['mean'], difference, places=9)
            self.assertAlmostEqual(
                bernoulli_gradient(logit, baseline=1-p)['variance'], 0)
        self.assertGreater(bernoulli_gradient(0, baseline=20)['variance'],
                           bernoulli_gradient(0)['variance'])

    def test_importance_and_support(self):
        result = importance_expectation([0.2, 0.8], [0.9, 0.1], [-1, 2])
        self.assertAlmostEqual(result, 1.4)
        with self.assertRaises(ValueError):
            importance_expectation([0.2, 0.8], [1, 0], [-1, 2])

    def test_self_centering_and_leave_one_out(self):
        for logit, count in itertools.product((-2, 0, math.log(4)), (2, 3, 4)):
            p = sigmoid(logit)
            exact = p * (1-p)
            self.assertAlmostEqual(
                bernoulli_batch_gradient(logit, count)['mean'],
                (1-1/count) * exact)
            self.assertAlmostEqual(
                bernoulli_batch_gradient(logit, count, True)['mean'], exact)
        self.assertEqual(bernoulli_batch_gradient(0.5, 1),
                         {'mean': 0.0, 'variance': 0.0})
        for count, leave_out in ((0, False), (13, False), (1, True)):
            with self.assertRaises(ValueError):
                bernoulli_batch_gradient(0, count, leave_out)

    def test_multistep_targets_and_gae(self):
        rewards, values = [0.2, -0.1, 1], [0.4, 0.5, 0.8, 0]
        for steps, expected in ((1, 0.65), (2, 0.758), (3, 0.92)):
            self.assertAlmostEqual(return_targets(rewards, values, 0.9, steps)[0],
                                   expected)
        self.assertAlmostEqual(
            generalized_advantages(rewards, values, 0.9, 0.8)[0], 0.44008)
        for discount, trace in itertools.product((0, 0.5, 0.9, 1),
                                                 (0, 0.4, 1)):
            residuals = [r + discount * values[t+1] - values[t]
                         for t, r in enumerate(rewards)]
            actual = generalized_advantages(rewards, values, discount, trace)
            for t in range(len(rewards)):
                independent = sum((discount*trace)**(j-t) * residuals[j]
                                  for j in range(t, len(rewards)))
                self.assertAlmostEqual(actual[t], independent)
                if trace == 1:
                    full = sum(discount**(j-t) * rewards[j]
                               for j in range(t, len(rewards)))
                    self.assertAlmostEqual(actual[t], full-values[t])
        self.assertEqual(return_targets([], [0], 1, 1), [])
        self.assertEqual(generalized_advantages([], [0], 1, 1), [])

    def test_target_contract_and_terminal_masks(self):
        self.assertEqual(return_targets([-2], [0.7, 0], 0.9, 5), [-2])
        self.assertEqual(generalized_advantages([-2], [0.7, 0], 0.9, 1), [-2.7])
        for rewards, values in (([1], [0]), ([1], [0, 10]),
                                ([float('nan')], [0, 0])):
            with self.assertRaises(ValueError):
                return_targets(rewards, values, 0.9, 1)
        with self.assertRaises(ValueError):
            return_targets([1], [0, 0], 0.9, 0)
        with self.assertRaises(ValueError):
            generalized_advantages([1], [0, 0], 0.9, 1.1)

    def test_grasp_critic_error_by_branches(self):
        # Enumerate action and outcome probabilities independently of value
        # formulas; action one is precise, zero is fast.
        for predicted_held, expected in ((1, 0.03), (1.5, 0.06375)):
            gradient = 0
            for action, success, cost in ((0, 0.6, 0.05), (1, 0.9, 0.2)):
                for held in (0, 1):
                    mass = 0.5 * (success if held else 1-success)
                    residual = -cost + 0.9*predicted_held*held - 0.55
                    gradient += mass*(action-0.5)*residual
            self.assertAlmostEqual(gradient, expected)

    def test_ppo_piecewise_and_derivative(self):
        for ratio, advantage in itertools.product((0, 0.5, 0.8, 1, 1.2, 1.5, 9),
                                                  (-2, 0, 2)):
            expected = (advantage * min(ratio, 1.2) if advantage >= 0
                        else advantage * max(ratio, 0.8))
            result = ppo_contribution(ratio, advantage, 0.2)
            self.assertAlmostEqual(result, expected)
            self.assertLessEqual(result, ratio*advantage)
        for ratio, advantage, slope in ((0.5, 2, 2), (1.5, 2, 0),
                                        (0.5, -2, 0), (1.5, -2, -2)):
            eps = 1e-5
            numeric = (ppo_contribution(ratio+eps, advantage, 0.2) -
                       ppo_contribution(ratio-eps, advantage, 0.2))/(2*eps)
            self.assertAlmostEqual(numeric, slope, places=8)
        for ratio, advantage, clip_range in ((-1, 2, 0.2), (1, 2, 0),
                                             (1, 2, 1), (1, float('nan'), 0.2)):
            with self.assertRaises(ValueError):
                ppo_contribution(ratio, advantage, clip_range)

    def test_replay_policy_identity(self):
        rewards, dynamics = [[0, 1]], [[[1], [1]]]
        for p, gamma in ((0.2, 0.9), (0.4, 0.8), (0.9, 0.9)):
            value = p/(1-gamma)
            backed = bellman([value], rewards, dynamics, gamma, [[1-p, p]])
            self.assertAlmostEqual(backed[0], value)
            q_zero, q_one = gamma*value, 1+gamma*value
            self.assertAlmostEqual((1-p)*q_zero+p*q_one, value)
        self.assertNotAlmostEqual(
            bellman([2], rewards, dynamics, 0.9, [[0.1, 0.9]])[0], 2)

    def test_dqn_selection_and_terminal(self):
        self.assertAlmostEqual(dqn_target(1, .9, False, [4, 3], [2, 5]), 5.5)
        self.assertAlmostEqual(dqn_target(1, .9, False, [4, 3], [2, 5], True), 2.8)
        self.assertEqual(dqn_target(-2, .9, True, [4, 3], [2, 5]), -2)
        self.assertEqual(dqn_target(0, 1, False, [1, 1], [2, 9], True), 2)
        for online, target in (([], []), ([1], [1, 2]), ([float('nan')], [1])):
            with self.assertRaises(ValueError):
                dqn_target(0, .9, False, online, target)

    def test_maximization_bias_by_enumeration(self):
        for count, expected in ((2, .5), (3, .75)):
            errors = list(itertools.product((-1, 1), repeat=count))
            self.assertAlmostEqual(sum(map(max, errors))/len(errors), expected)
            total = 0
            for online, target in itertools.product(errors, repeat=2):
                total += dqn_target(0, 1, False, online, target, True)
            self.assertAlmostEqual(total/len(errors)**2, 0)

    def test_delivery_chain_backups(self):
        rewards = [[0, 0], [0, 0], [0, 1], [0, 0]]
        dynamics = [[[1, 0, 0, 0], [0, 1, 0, 0]],
                    [[0, 1, 0, 0], [0, 0, 1, 0]],
                    [[0, 0, 1, 0], [0, 0, 0, 1]],
                    [[0, 0, 0, 1], [0, 0, 0, 1]]]
        values = [0]*4
        for _ in range(3):
            values = bellman(values, rewards, dynamics, .9)
        for actual, expected in zip(values, [.81, .9, 1, 0]):
            self.assertAlmostEqual(actual, expected)
        self.assertEqual(bellman(values, rewards, dynamics, .9), values)

    def test_expectile_analytic_pair(self):
        for tau in (0.1, 0.5, 0.9):
            self.assertAlmostEqual(expectile([0, 10], tau), 10 * tau)
        self.assertEqual(expectile([3, 3, 3], 0.7), 3)

    def test_preference_stability_and_gradient(self):
        for gap in (-1000, -5, 0, math.log(3), 5, 1000):
            loss, derivative = preference_loss(gap)
            self.assertTrue(math.isfinite(loss))
            eps = 1e-5
            numeric = (preference_loss(gap+eps)[0]-
                       preference_loss(gap-eps)[0])/(2*eps)
            self.assertAlmostEqual(derivative, numeric, places=7)
        self.assertEqual(preference_loss(-1000), (1000, -1))
        self.assertAlmostEqual(preference_loss(math.log(3))[0], math.log(4/3))

    def test_dpo_margin_and_log_gradient(self):
        logs = [math.log(.6), math.log(.3), math.log(1/3), math.log(1/3)]
        margin, loss, derivative = dpo_pair(*logs, 1)
        self.assertAlmostEqual(margin, math.log(2))
        self.assertAlmostEqual(loss, math.log(1.5))
        self.assertAlmostEqual(derivative, -1/3)
        for beta in (.2, 1, 2):
            result = dpo_pair(*logs, beta)
            for i, sign in ((0, 1), (1, -1)):
                eps = 1e-5
                plus, minus = logs.copy(), logs.copy()
                plus[i] += eps
                minus[i] -= eps
                numeric = (dpo_pair(*plus, beta)[1]-
                           dpo_pair(*minus, beta)[1])/(2*eps)
                self.assertAlmostEqual(numeric, sign*beta*result[2], places=8)
        other = dpo_pair(math.log(.06), math.log(.03), logs[2], logs[3], 1)
        self.assertAlmostEqual(other[1], loss)

    def test_reward_policy_roundtrip(self):
        reference, policy, beta = [.2, .3, .5], [.6, .1, .3], .7
        rewards = [beta*math.log(p/q) for p, q in zip(policy, reference)]
        recovered = regularized_policy(rewards, reference, beta)
        for actual, expected in zip(recovered, policy):
            self.assertAlmostEqual(actual, expected)
        partition = sum(q*math.exp(r/beta) for q, r in zip(reference, rewards))
        self.assertAlmostEqual(partition, 1)
        shifted = regularized_policy([r+7 for r in rewards], reference, beta)
        for actual, expected in zip(shifted, policy):
            self.assertAlmostEqual(actual, expected)

    def test_source_classifier_density_not_success(self):
        self.assertAlmostEqual(source_classifier(.1, 1), 1/11)
        self.assertAlmostEqual(source_classifier(1, .8), 1/1.8)
        self.assertEqual(source_classifier(1, 1), .5)
        self.assertEqual(source_classifier(0, 1), 0)
        self.assertEqual(source_classifier(1, 0), 1)
        with self.assertRaises(ValueError):
            source_classifier(0, 0)

    def test_cql_gradient_and_shift(self):
        values, behavior = [0, math.log(3)], [1, 0]
        penalty, gradient = cql_penalty(values, behavior, 2)
        self.assertAlmostEqual(penalty, 2*math.log(4))
        for i, expected in enumerate((-1.5, 1.5)):
            self.assertAlmostEqual(gradient[i], expected)
            eps = 1e-5
            plus, minus = values.copy(), values.copy()
            plus[i] += eps
            minus[i] -= eps
            numeric = (cql_penalty(plus, behavior, 2)[0]-
                       cql_penalty(minus, behavior, 2)[0])/(2*eps)
            self.assertAlmostEqual(gradient[i], numeric, places=8)
        shifted, _ = cql_penalty([q+1000 for q in values], behavior, 2)
        self.assertAlmostEqual(shifted, penalty)
        with self.assertRaises(ValueError):
            cql_penalty([1, 2], [.2, .2])

    def test_expectile_loss_geometry(self):
        values = [0]*9 + [10]
        self.assertAlmostEqual(expectile(values, .9), 5)
        for tau in (.2, .7, .9):
            fit = expectile(values, tau)
            self.assertAlmostEqual(expectile([-x for x in values], 1-tau), -fit)
            self.assertAlmostEqual(expectile([3*x+7 for x in values], tau), 3*fit+7)
            def loss(v):
                return sum((tau if x >= v else 1-tau)*(x-v)**2
                           for x in values)
            eps = 1e-4
            derivative = (loss(fit+eps)-loss(fit-eps))/(2*eps)
            self.assertAlmostEqual(derivative, 0, places=7)
            self.assertLessEqual(loss(fit), loss(fit+eps))
            self.assertLessEqual(loss(fit), loss(fit-eps))

    def test_offline_actor_and_luck(self):
        policy = regularized_policy([1, 0], [.1, .9], .5)
        self.assertAlmostEqual(policy[0], .1*math.exp(2)/(.1*math.exp(2)+.9))
        shifted = regularized_policy([101, 100], [.1, .9], .5)
        self.assertAlmostEqual(policy[0], shifted[0])
        self.assertEqual(expectile([5, 5], .9), 5)
        self.assertAlmostEqual(expectile([0, 10], .9), 9)

    def test_regularized_policy_stationarity(self):
        rewards, reference, beta = [0, 2, -1], [0.2, 0.5, 0.3], 0.8
        pi = regularized_policy(rewards, reference, beta)
        conditions = [r - beta * (math.log(p / q) + 1)
                      for r, p, q in zip(rewards, pi, reference)]
        self.assertLess(max(conditions) - min(conditions), 1e-12)
        self.assertAlmostEqual(sum(pi), 1)
        self.assertEqual(regularized_policy([3, 3], [0.5, 0.5], 1),
                         [0.5, 0.5])

    def test_reasoning_progress_and_group(self):
        progress = prefix_progress([.4, .8, .3, 1])
        for actual, expected in zip(progress, [.4, -.5, .7]):
            self.assertAlmostEqual(actual, expected)
        self.assertAlmostEqual(sum(progress), .6)
        adv = group_advantages([1, 0, 0, 0])
        self.assertAlmostEqual(adv[0], math.sqrt(3))
        self.assertAlmostEqual(sum(adv), 0)
        self.assertAlmostEqual(sum(a*a for a in adv)/4, 1)
        self.assertEqual(group_advantages([1, 1]), [0, 0])
        self.assertEqual(group_advantages([0, 0]), [0, 0])
        self.assertEqual(prefix_progress([.2, .2]), [0])
        with self.assertRaises(ValueError):
            prefix_progress([0, 2])
        with self.assertRaises(ValueError):
            group_advantages([])

    def test_reasoning_sample_coverage(self):
        self.assertAlmostEqual(success_at_k(.2, 4), .5904)
        for k in range(6):
            exhaustive = sum(.2**sum(bits)*.8**(k-sum(bits))
                             for bits in itertools.product((0, 1), repeat=k)
                             if any(bits))
            self.assertAlmostEqual(success_at_k(.2, k), exhaustive)
        self.assertAlmostEqual(success_at_k(.8, 2), .96)
        self.assertAlmostEqual(success_at_k(.2, 2), .36)
        with self.assertRaises(ValueError):
            success_at_k(.2, -1)

    def test_planning_gradient_and_optimum(self):
        actions = [.1, -.2, .5]
        cost, gradient = quadratic_plan(actions, state=.2, target=2)
        for i in range(len(actions)):
            plus, minus = actions[:], actions[:]
            plus[i] += 1e-5
            minus[i] -= 1e-5
            numeric = (quadratic_plan(plus, .2, 2)[0]
                       - quadratic_plan(minus, .2, 2)[0])/2e-5
            self.assertAlmostEqual(gradient[i], numeric, places=8)
        optimum = [1/2.1]*2
        cost, gradient = quadratic_plan(optimum)
        self.assertAlmostEqual(cost, 1/21)
        for g in gradient:
            self.assertAlmostEqual(g, 0)
        old_cost, current_gradient = quadratic_plan(actions)
        lower = quadratic_plan([a-.01*g for a, g in zip(actions, current_gradient)])
        self.assertLess(lower[0], old_cost)
        first = optimum[0]
        disturbed = first+.2
        repaired = (1-disturbed)/1.1
        open_error = disturbed+first-1
        closed_error = disturbed+repaired-1
        self.assertLess(abs(closed_error), abs(open_error))

    def test_elite_fit_and_multimodal_failure(self):
        mean, variance = elite_fit([-2, -1, 0, 1, 2], [-9, -4, -1, 0, -1], 2)
        self.assertAlmostEqual(mean, .5)
        self.assertAlmostEqual(variance, .25)
        mean, variance = elite_fit([-1, 0, 1], [0, -1, 0], 2)
        self.assertEqual(mean, 0)
        self.assertEqual(variance, 1)
        self.assertLess(-(mean**2-1)**2, 0)
        with self.assertRaises(ValueError):
            elite_fit([1], [2], 0)

    def test_goal_relabel_reward_and_terminal(self):
        self.assertEqual(goal_transition_target(1, 2, 5), (-1, False, 3.5))
        self.assertEqual(goal_transition_target(1, 1, 5), (0, True, 0))
        self.assertEqual(goal_transition_target(1, 1, 5,
                         terminate_on_success=False), (0, False, 4.5))
        self.assertEqual(goal_transition_target(1.01, 1, 5, tolerance=.02),
                         (0, True, 0))
        self.assertEqual(goal_transition_target(0, 1, 5, discount=0),
                         (-1, False, -1))
        with self.assertRaises(ValueError):
            goal_transition_target(0, 1, 5, tolerance=-1)

    def test_task_relabel_keeps_behavior_probability(self):
        behavior = [.8, .2]
        target = [.2, .8]
        values = [1, 0]
        self.assertAlmostEqual(importance_expectation(target, behavior, values), .2)
        incorrectly_unweighted = sum(p*v for p, v in zip(behavior, values))
        self.assertAlmostEqual(incorrectly_unweighted, .8)
        self.assertNotAlmostEqual(incorrectly_unweighted, .2)

    def test_meta_task_posterior(self):
        first = task_posterior([.5, .5], [.8, .2])
        self.assertEqual(first, [.8, .2])
        second = task_posterior(first, [.8, .2])
        self.assertAlmostEqual(second[0], 16/17)
        negative = task_posterior(first, [.2, .8])
        self.assertAlmostEqual(negative[0], .5)
        joint = task_posterior([.5, .5], [.8**2, .2**2])
        self.assertAlmostEqual(joint[0], second[0])
        with self.assertRaises(ValueError):
            task_posterior([.5, .5], [0, 0])

    def test_information_acquisition_budget(self):
        probe_cost = .2
        uninformed_reward = .5
        def probe_return(budget):
            return -probe_cost+budget-1
        self.assertLess(probe_return(1), uninformed_reward)
        self.assertLess(probe_return(2), 2*uninformed_reward)
        self.assertGreater(probe_return(3), 3*uninformed_reward)
        corridors, travel, sign_cost = 8, 10, 1
        # Failed corridor costs a round trip; the successful corridor costs one.
        expected_no_sign = corridors*travel
        expected_with_sign = sign_cost+travel
        self.assertEqual(expected_no_sign, 80)
        self.assertEqual(expected_with_sign, 11)

    def test_invalid_domains(self):
        for p in (-0.1, 1.1, float('nan'), True):
            with self.assertRaises(ValueError):
                absorbing_imitation_cost(p, 10)
        for steps in (-1, 1.5, True):
            with self.assertRaises(ValueError):
                model_mismatch_bound(0.1, steps)
        with self.assertRaises(ValueError):
            regularized_policy([0, 1], [1, 0], 1)
        with self.assertRaises(ValueError):
            expectile([0, 1], 1)


if __name__ == '__main__':
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(LabTests))
    if not result.wasSuccessful():
        raise SystemExit(1)
    print(json.dumps({
        'tests_run': result.testsRun,
        'imitation_cost_e001_T100': absorbing_imitation_cost(0.01, 100),
        'gradient_p08_no_baseline': bernoulli_gradient(math.log(4)),
        'gradient_p08_value_baseline': bernoulli_gradient(
            math.log(4), baseline=0.8),
        'gradient_p08_optimal_baseline': bernoulli_gradient(
            math.log(4), baseline=0.2),
        'expectile_09_of_0_10': expectile([0, 10], 0.9),
        'kl_regularized_policy': regularized_policy([0, 1], [0.5, 0.5], 1),
        'model_mismatch_e002_T20': model_mismatch_bound(0.02, 20),
    }, indent=2))
