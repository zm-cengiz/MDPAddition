# CPS824/CP8319 - Assignment 2 Part 5
# Zehra Cengiz 501185527
# Ansh Sapra 501165072
#
# addition algorithm with MDP planning (policy iteretion + value iteretian)
# the agent learns to add 4-digit numbers right to left
#
# state is a tuple: (mask, sum1, sum2, sum3, sum4, carry2, carry3, carry4, carry5)
#   mask tracks which columns have been processed (4 bits)
#   sum_k = digit result for column k, carry_k = carry into column k
#
# actions are add(i,j,k) where i,j,k in {1,2,3,4}
#   computes digit1[i] + digit2[j] + carry[k]
#   reward is -1 for mismatched indicies, +1 for correct same-column, 0 otherwise
# gamma = 0.9

import numpy as np
from itertools import product
from collections import deque


class AdditionMDP:
    def __init__(self, num1, num2, gamma=0.9):
        self.num1 = num1
        self.num2 = num2
        self.gamma = gamma

        # split both numbers into digit arrays (index 1=ones, 2=tens, etc)
        self.d1 = [0, 0, 0, 0, 0]
        tmp = num1
        for k in range(1, 5):
            self.d1[k] = tmp % 10
            tmp //= 10

        self.d2 = [0, 0, 0, 0, 0]
        tmp = num2
        for k in range(1, 5):
            self.d2[k] = tmp % 10
            tmp //= 10

        # compute the right answer so we can check the agent's work
        self.correct_result = [0, 0, 0, 0, 0]
        self.correct_carry = [0, 0, 0, 0, 0, 0]
        for k in range(1, 5):
            tot = self.d1[k] + self.d2[k] + self.correct_carry[k]
            self.correct_result[k] = tot % 10
            self.correct_carry[k+1] = tot // 10

        self.answer = num1 + num2

        # 64 possible actions (all combos of i,j,k from 1-4)
        self.actions = list(product(range(1, 5), repeat=3))

        self.build_mdp()

    def is_terminal(self, state):
        return state[0] == 15  # all 4 bits set = 0b1111

    def get_transition(self, state, action_idx):
        if self.is_terminal(state):
            return state, 0.0

        i, j, k = self.actions[action_idx]
        mask = state[0]
        bit = 1 << (k - 1)

        if mask & bit:  # column already processed
            return state, 0.0

        sums = list(state[1:5])
        carries = list(state[5:9])

        carry_in = 0 if k == 1 else carries[k - 2]

        val = self.d1[i] + self.d2[j] + carry_in
        digit = val % 10
        carryOut = val // 10

        sums[k-1] = digit
        carries[k-1] = carryOut
        new_mask = mask | bit

        next_s = (new_mask,) + tuple(sums) + tuple(carries)

        # reward: penalize wrong column indices, bonus for correct digit
        if i != j or i != k:
            reward = -1.0
        elif digit == self.correct_result[k]:
            reward = 1.0
        else:
            reward = 0.0

        return next_s, reward

    def build_mdp(self):
        self.start = (0, 0, 0, 0, 0, 0, 0, 0, 0)

        # BFS from start to find all reachable states
        visited = {self.start}
        queue = deque([self.start])
        while queue:
            s = queue.popleft()
            if self.is_terminal(s):
                continue
            for a in range(len(self.actions)):
                ns, _ = self.get_transition(s, a)
                if ns not in visited:
                    visited.add(ns)
                    queue.append(ns)

        self.all_states = sorted(visited)
        self.state_to_idx = {s: i for i, s in enumerate(self.all_states)}
        self.num_states = len(self.all_states)
        self.num_actions = len(self.actions)

        # T[s,a] = index of next state, R[s,a] = reward
        self.T = np.zeros((self.num_states, self.num_actions), dtype=np.int32)
        self.R = np.zeros((self.num_states, self.num_actions))

        for si in range(self.num_states):
            for ai in range(self.num_actions):
                ns, r = self.get_transition(self.all_states[si], ai)
                self.T[si, ai] = self.state_to_idx[ns]
                self.R[si, ai] = r

    def value_iteration(self, tol=1e-10, max_iter=10000):
        V = np.zeros(self.num_states)

        for it in range(max_iter):
            Q = self.R + self.gamma * V[self.T]
            new_V = np.max(Q, axis=1)
            diff = np.max(np.abs(new_V - V))
            V = new_V
            if diff < tol:
                break

        Q = self.R + self.gamma * V[self.T]
        policy = np.argmax(Q, axis=1)
        return V, policy, it + 1

    def policy_iteration(self, tol=1e-10, max_iter=1000):
        policy = np.zeros(self.num_states, dtype=np.int32)

        for iteration in range(max_iter):
            # evaluate current policy
            R_pi = np.array([self.R[s, policy[s]] for s in range(self.num_states)])
            T_pi = np.array([self.T[s, policy[s]] for s in range(self.num_states)])

            V = np.zeros(self.num_states)
            for _ in range(10000):
                new_V = R_pi + self.gamma * V[T_pi]
                if np.max(np.abs(new_V - V)) < tol:
                    break
                V = new_V

            # improve
            Q = self.R + self.gamma * V[self.T]
            new_policy = np.argmax(Q, axis=1)

            if np.array_equal(new_policy, policy):
                return V, policy, iteration + 1
            policy = new_policy

        return V, policy, max_iter

    def run_policy(self, policy):
        steps = []
        state = self.start
        si = self.state_to_idx[state]

        for _ in range(10):  # shouldn't need more than ~4 but just in case
            if self.is_terminal(state):
                break
            ai = policy[si]
            action = self.actions[ai]
            r = self.R[si, ai]
            steps.append((state, action, r))
            si = self.T[si, ai]
            state = self.all_states[si]

        return steps, state

    def get_sum_from_state(self, state):
        s1, s2, s3, s4 = state[1], state[2], state[3], state[4]
        carry5 = state[8]
        total = s4*1000 + s3*100 + s2*10 + s1
        if carry5:
            total += 10000
        return total


def show_results(mdp, name, V, policy, iters):
    print(f"\n--- {name} ---")
    print(f"Converged in {iters} iterations")

    start_idx = mdp.state_to_idx[mdp.start]
    print(f"Value of initial state: {V[start_idx]:.6f}")

    steps, final = mdp.run_policy(policy)
    total_r = 0.0

    col_name = {1: "ones", 2: "tens", 3: "hundreds", 4: "thousands"}

    print(f"\nAction sequence:")
    print(f"  Step  Action          Column        Reward    Carries")
    print(f"  " + "-"*60)

    for step_num, (state, action, reward) in enumerate(steps):
        i, j, k = action
        total_r += (mdp.gamma ** step_num) * reward

        ns, _ = mdp.get_transition(state, mdp.actions.index(action))
        c = ns[5:9]

        if i == j == k:
            col = col_name[k]
        else:
            col = "MIXED"

        print(f"  {step_num+1}     add({i},{j},{k})       {col:<13} {reward:+.0f}        {c}")

    if mdp.is_terminal(final):
        computed = mdp.get_sum_from_state(final)
        is_right = (computed == mdp.answer)

        print(f"\nFinal sum digits: {final[1:5]}")
        print(f"Final carry out:  {final[8]}")
        if is_right:
            print(f"Computed: {computed} (CORRECT, expected {mdp.answer})")
        else:
            print(f"Computed: {computed} (WRONG, expected {mdp.answer})")
        print(f"Total discounted reward: {total_r:.4f}")


def main():

    num1 = 1234
    num2 = 5678

    gamma = 0.9

    # split digits for display
    d1 = [0]*5
    d2 = [0]*5
    tmp1, tmp2 = num1, num2
    for k in range(1, 5):
        d1[k] = tmp1 % 10
        d2[k] = tmp2 % 10
        tmp1 //= 10
        tmp2 //= 10

    # manual addition for display
    correct_r = [0]*5
    correct_c = [0]*6
    for k in range(1, 5):
        tot = d1[k] + d2[k] + correct_c[k]
        correct_r[k] = tot % 10
        correct_c[k+1] = tot // 10

    print(f"\nProblem: {num1} + {num2} = {num1 + num2}")
    print(f"Digit1 (ones to thousands): {d1[1:]}")
    print(f"Digit2 (ones to thousands): {d2[1:]}")
    print(f"Correct result digits: {correct_r[1:]}")
    print(f"Correct carries: {correct_c[1:]}")
    print(f"Gamma: {gamma}")

    mdp = AdditionMDP(num1, num2, gamma)
    print(f"Number of reachable states: {mdp.num_states}")
    print(f"Number of actions: {mdp.num_actions}")

    # run both methods
    V_vi, pol_vi, iters_vi = mdp.value_iteration()
    show_results(mdp, "VALUE ITERATION", V_vi, pol_vi, iters_vi)

    V_pi, pol_pi, iters_pi = mdp.policy_iteration()
    show_results(mdp, "POLICY ITERATION", V_pi, pol_pi, iters_pi)

    # compare
    print(f"\n--- COMPARISON ---")
    match = np.allclose(V_vi, V_pi, atol=1e-6)
    print(f"Value functions match: {match}")

    traj_vi, _ = mdp.run_policy(pol_vi)
    traj_pi, _ = mdp.run_policy(pol_pi)

    order_vi = [a[2] for _, a, _ in traj_vi if a[0] == a[1] == a[2]]
    order_pi = [a[2] for _, a, _ in traj_pi if a[0] == a[1] == a[2]]

    print(f"VI column order: {order_vi}")
    print(f"PI column order: {order_pi}")

if __name__ == "__main__":
    main()
