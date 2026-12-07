# Fall 2017 Deep Reinforcement Learning (1) — author source notes

Owner: `/root/rnn_recursive_continue`. Prefix: `20261121-fall2017-deeprl1-full`.
Official PDF: `sources/pdf/mlds2017-fall-deeprl1.pdf`, 79 pages, text and all native contact sheets read.
Both complete recordings transcribed with OpenAI Audio API `gpt-transcribe`; all 36 transcript files read in full.
Thu `hcolpnghGBY`: 6705.295964 seconds, 19 overlapping clips. Mon `yQdD_R_I6vc`: 5889.369977 seconds, 17 clips.

## Content that must survive into the lesson

- Source instructor is Yun-Nung (Vivian) Chen; official slides credit David Silver and Hung-Yi Lee. Treat these two recordings as two complete versions of the same lesson.
- Opening connects to the just-introduced Atari homework: policy gradient and DQN, start early because interaction-based training takes time. DQN engineering and advanced actor–critic belong to the next class; here give the foundational mechanism plus an executable small experiment.
- Supervised pairs versus feedback from consequences: Sai in Hikaru no Go gives a move-level teaching signal; an actual game only reports win/loss later. The customer-service example starts with paired greetings, then a conversation ends in an unhappy customer; credit must be assigned to preceding decisions. Explain ordering relative to independent paired examples; supervised sequence tasks can also model time.
- Actions alter subsequent observations/data: moving left versus right, placing a stone in a different location, and eliciting a different customer reply.
- RL defines a decision objective; neural networks learn useful representations from raw pixels and sensors. Breakout, 3-D navigation, robot grasping, recommendations and dialogue are concrete settings. The lecture's RL+DL=general intelligence line is a historical aspiration.
- Agent/environment interaction: at time t agent has O_t,R_t then chooses A_t; environment supplies O_(t+1),R_(t+1). The Space Invaders illustrations instead attach r_t to a_t. Explicitly map these two local conventions.
- State as history summary, agent state versus private environment state, useful versus irrelevant information. Markov means the conditional law of the next state given the current state (and action in controlled processes) is sufficient; stochasticity remains. The Thu post-break student question asks whether current state contains the earlier information: retain only what is sufficient to predict/control, rather than losslessly reconstruct all history.
- POMDP: full history, belief over hidden environment states, or learned recurrent representation. Include a numerical belief update; make the probability conditioning explicit. A learned hidden vector is an implementation choice, not automatically a sufficient statistic.
- Reward design determines what improves: win/loss versus margin of victory, conversational duration plus relevance/engagement. Sparse rewards make credit assignment hard. Sacrificing immediate reward for later gain: environmental impact, delayed projectile, sacrificing stones to win a game.
- Robot spills water → negative feedback; then cleans the floor → positive feedback. Policy maps the available state/observation representation to an action or action distribution.
- AlphaGo: supervised imitation of expert games then self-play. The lecture discusses the recently published 2017 AlphaGo Zero. Use the primary paper to clarify that Zero receives game rules and uses self-play without human game examples; one Thu phrase incorrectly says it knows no rules. Do not infer that training time must always be longer; preserve lecturer's application advice as such.
- Chatbot examples: How are you? / Bye bye gets −10; Hello / Hi gets +3. Self-play can produce repeated See you versus a coherent age conversation. A reward needs a definition; generated conversations alone provide no win/loss rule.
- Space Invaders: state image, left/right/fire, aliens, shield, episode ends. The score change is the reward: Thu 0→5 then 5→20 means rewards5 and15; Mon0→5→10 means5 and5. Accumulating displayed cumulative score would count earlier gains repeatedly. Preserve this oral detail.
- Both recordings merely refer to application links (no long embedded demos played there); Mon explicitly mentions training driving in a simulator.
- Student Markov chain: all graph transitions from original p39, not inferred. p40 adds state-associated reward; p41 offers actions and action-conditioned transitions. Explain how decision changes the transition law; it is more than moving words from nodes to arrows.
- Return with gamma, expected return, reward and return as distinct quantities. Lecturer explains gamma as discounting distant uncertainty; explain mathematically as chosen preference for later rewards, with bounded-return role and a concrete gamma threshold example.
- Q^pi(s,a) fixes the first action and follows pi thereafter. Bellman expectation averages future states and actions. Q* uses max over actions after seeing the next state; the p47 informal per-step max-reward display must be interpreted through its correct final Bellman equation, not as independent greedy immediate rewards.
- Tabular computation versus function approximation: board cells black/white/empty imply combinatorial states; function outputs a prediction even for unseen feature vectors. Two network interfaces: concatenate s,a→scalar or s→all discrete-action values. Add shape-explicit example and semi-gradient target calculation.
- Value iteration index i is a sweep count, not environment time t (Mon makes this explicit). Real sampled Q-learning differs from full expectation sweeps; illustrate both with same environment.
- Deterministic versus stochastic policy; sampling permits exploration of low-current-estimate actions. A stochastic policy outputs a distribution and the action is sampled. p52's printed equality a=pi(a|s,u) should be written correctly in teaching math.
- Policy objective uses gradient ascent (lecturer explicitly corrects loose SGD wording). The homework uses full-episode Monte Carlo REINFORCE, hence waits for the episode return; other actor–critic/bootstrapped PG methods can update earlier. Explain this precise scope.
- p53 stochastic PG needs action averaging and properly defined discounted occupancy. Deterministic PG is a chain derivative through a continuous real-valued action, not merely many sequential decisions. Peer is reading Silver2014 theorem.
- Model predicts transition distribution P(s'|s,a) and expected immediate reward. Known simulator or learned model supports planning. Uncertainty can be in the model; learning a model is possible from interactions.
- Original maze: reward−1 per move, four directions, value numbers and policy arrows. Source p57 labels single-state values Q_pi(s); use V_pi(s). Final displayed cell has value−1 because terminal goal is one step outside. The p59 simplified model map differs from the full p56–58 maze; do not silently use it as identical geometry.
- Value / policy / actor–critic axis and model-free / model-based axis overlap; model-free may contain networks and recurrent hidden states. What is absent is an explicit transition/reward prediction model used for planning.
- Learning from real interactions versus planning through a model; tree search and Monte Carlo tree search mentioned. Exploration versus exploitation: 100 familiar choices among10000, or10 known plus3 unseen; choosing current best can miss better unseen choices, excessive random trials cost return.
- MUSE: apple fruit/company; rock/rocks versus rock-and-roll breaks a naive one-vector relation. Selector acts on context, representation learns selected sense pairs, collocation feedback trains selector. ASR repeatedly says sentence/state; original title and equations establish **sense**.
- MUSE selector is CBOW-style using word embeddings P and word-specific Q_i; policy softmax logits versus value sigmoid q. Representation uses U_target and V_collocate sense embeddings with SGNS dot products. Spoken cosine shorthand must be tied to the actual dot-product likelihood formula; nearest-neighbor evaluation can use cosine.
- MUSE each sampled word pair receives separate context-based sense choices; selected pair trains representation, reward trains selector. Unsupervised refers to no human sense labels. Semantic names are post-hoc interpretations of latent indices.
- Qualitative: tie scoreless/otl/shootout/6-6/hingis/3-3/7-7/0-0 versus pants/trousers/shirt/juventus/blazer/socks/anfield. blackberry fruit-related cranberries/maple/vaccinium/apricot/apple versus smartphones/sap/microsoft/ipv6/smartphone. Some neighbors are imperfect; retain actual lists.
- Actual video embedding-projector demo: alpha1 Greek-letter/beta neighborhood versus alpha3 described as restaurant; directional1 physics-related versus directional3 math-related. Extract readable original frames, inspect exact words before interpreting. Static official p77 has only opening cloud; oral/video carry these details.

## Designated reading peer

`/root/special_networks_peer`: Sutton exact November5,2017 Complete Draft (445PDFpages), Ross2013 thesis Introduction PDF19–42 (printed3–26), MUSE11PDFpages. Actual read scope will be explicit.
MUSE source corrections already independently native-confirmed: Eq4 negative samples logσ(−UᵀV); Appendix p11 negative dot-product optimum should be−∞ though printed+∞. Eq6 target→collocate orientation versus reversed conditional in Eq9. Policy Appendix nonpositive log rewards describes one sampled update; expected score-function gradient can improve better actions. Boltzmann uses Eq1 raw logits, not softmax(sigmoid q). Epsilon.05 uniform over all3 senses means best probability.9666667.

## Completed native image reading

- Official pages 1–79: all 14 native contact sheets; individual pages 39,40,41,53,57,58,59,72,73.
- Both recordings: all 631 standard candidates, through Thu 38 and Mon 33 native sheets.
- Mon live demo: all six dense contact sheets, plus individual selected 5752/5776-second frames.
- Every published original frame and all six cropped Ross figures opened individually at native size; all seven generated plots likewise read.
- Final manuscript: 104 sections, 75 figures, 32 MC and 30 worked solutions. Notebook: 64 cells, all 32 executed code outputs read, seven embedded figures.
- The complete SGNS reward and the positive-only illustration are explicitly separated; the alternating value target is recomputed after the U/V update.
