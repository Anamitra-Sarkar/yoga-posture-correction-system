# What differs between the original 10-page paper and the 7-page paper

Original: `paper/` (10 pages, unchanged, git commit 51e55b3). Final: `paper_7page/asanaai_research_paper_7page.pdf` (7 pages, IEEE conference class). Text below is copied word for word from the original source.

## Summary

- Author block: exactly as in the original (three names on the first row, two on the second, same affiliation lines); the only change is that the word Supervisor was removed from Sujit Chakraborty's name; his block keeps `Assistant Professor, CSE`.
- Kept as in the original: Table of related systems (columns merged, same cell contents), the three charts (Fig. 2), Tables II, III and IV, Fig. 1, all 33 references with their DOIs, all headline results and caveats.
- Removed or condensed to fit 7 pages: the two screenshot figures, the network block-diagram figure, the hidden-joint, efficiency and phone tables (their numbers are now in sentences), the Contributions list, the Discussion recap of the six open problems, the cost-efficiency paragraph, and many sentences shortened. Everything removed is listed below.

## Part A. Whole blocks of the original that are not in the 7-page paper

### A1. from `s3_method.tex`

```latex
\begin{figure*}[t]
\centering
\begin{minipage}[b]{0.50\textwidth}\centering
\resizebox{\linewidth}{!}{\input{fig_resmlp}}\\[2pt]
{\footnotesize (a) The 3-head residual MLP and the cascade.}
\end{minipage}\hfill
\begin{minipage}[b]{0.47\textwidth}\centering
\resizebox{\linewidth}{!}{\input{fig_stgcn}}\\[2pt]
{\footnotesize (b) The skeleton-graph flow check.}
\end{minipage}
\caption{The two learned models. $P$ is the number of pose classes. For a vocabulary of 20--25 classes the MLP has about 0.36\,M parameters, and the nine-class ST-GCN about 0.89\,M (counted from the model definitions).}
\label{fig:models}
\end{figure*}
```

### A2. from `s5_results.tex`

```latex
\begin{table}[t]
\centering\footnotesize
\caption{Recovering hidden joints: median joint-angle error in degrees (bold: lower).}\label{tab:cliff}
\begin{tabular}{@{}lrr@{}}
\toprule
Subset ($n$) & Mirror & CLIFF \\ \midrule
All (141) & $8.6$ & $\mathbf{5.8}$ \\
Symmetric stances (117) & $\mathbf{5.2}$ & $6.1$ \\
Tree, asymmetric (24) & $20.1$ & $\mathbf{4.8}$ \\
Left leg hidden (47) & $16.2$ & $\mathbf{6.2}$ \\
Right arm hidden (47) & $\mathbf{4.9}$ & $15.1$ \\
Both feet hidden (47) & $6.1$ & $\mathbf{4.7}$ \\ \bottomrule
\end{tabular}
\end{table}
```

### A3. from `s5_results.tex`

```latex
\begin{table}[t]
\centering\footnotesize
\caption{Model size and measured latency.}\label{tab:eff}
\begin{tabular}{@{}lr@{}}
\toprule
Item & Measured \\ \midrule
Pose MLP (two models, cascade) & 0.36\,M parameters each \\
ST-GCN flow check & 0.89\,M parameters \\
Server compute per frame, median (p95) & 7--9\,ms (8--11\,ms) \\
Peak server memory, three networks & 324\,MB \\
Round trip, median (p95), $n{=}32$ & 967\,ms (1{,}266\,ms) \\
Phone engine, 1 / 2 / 3 workers & 7.3 / 19 / 24 results/s \\
Mesh recovery (CLIFF), 2 CPU threads & 164\,ms per image \\ \bottomrule
\end{tabular}
\end{table}
```

### A4. from `s5_results.tex`

```latex
\begin{table}[t]
\centering\footnotesize
\caption{On-phone photo test (photos correct / tested; a pose passes at 50\% or more). Two photos had no person found.}\label{tab:phone}
\begin{tabular}{@{}lc@{\hspace{8pt}}lc@{\hspace{8pt}}lc@{}}
\toprule
Pose & Correct & Pose & Correct & Pose & Correct \\ \midrule
Tree & 6/6 & Triangle & 5/5 & Warrior II & 3/3 \\
Downward dog & 4/4 & Seated easy & 4/5 & Plank & 3/4 \\
Chair & 3/5 & Corpse & 2/4 & Child's pose & 1/3 \\
Cobra & 1/5 & Mountain & 0/5 & & \\ \bottomrule
\end{tabular}
\end{table}
```

### A5. from `s5_results.tex`

```latex
\begin{figure*}[t]
\centering
\begin{subfigure}[t]{0.165\textwidth}\centering\includegraphics[width=\linewidth]{figures/ui_triangle_en.jpg}\caption{English, light}\end{subfigure}\hfill
\begin{subfigure}[t]{0.165\textwidth}\centering\includegraphics[width=\linewidth]{figures/ui_chair_hi.jpg}\caption{Hindi, 51\% form}\end{subfigure}\hfill
\begin{subfigure}[t]{0.165\textwidth}\centering\includegraphics[width=\linewidth]{figures/ui_warrior_bn_dark.jpg}\caption{Bengali, dark}\end{subfigure}\hfill
\begin{subfigure}[t]{0.165\textwidth}\centering\includegraphics[width=\linewidth]{figures/ui_guided_wrong.jpg}\caption{Guided: wrong pose}\end{subfigure}\hfill
\begin{subfigure}[t]{0.165\textwidth}\centering\includegraphics[width=\linewidth]{figures/landing_light.jpg}\caption{Landing page}\end{subfigure}
\caption{The deployed interface on a POCO M7 Pro, a credited Wikimedia photograph standing in for the camera (no live person): (a)~Trikonasana, 95\%; (b)~Utkatasana with the Hindi cue, 51\% in amber and a chip naming the joints not checked; (c)~Virabhadrasana~II in Bengali; (d)~guided mode with Vrikshasana selected while a Warrior~II photo is shown: the score is withheld and the app names the pose it sees; (e)~the public landing page. Photos by Kennguru (a, b; CC BY 3.0) and lululemon athletica (c, d; CC BY 2.0), via Wikimedia Commons.}
\label{fig:ui}
\end{figure*}
```

### A6. from `s5_results.tex`

```latex
\begin{figure*}[t]
\centering
\begin{subfigure}[t]{0.19\textwidth}\centering\includegraphics[width=\linewidth]{figures/oc_plank_hidden.jpg}\caption{Hidden joints not coached}\end{subfigure}\hfill
\begin{subfigure}[t]{0.19\textwidth}\centering\includegraphics[width=\linewidth]{figures/cal_countdown.jpg}\caption{Calibration: 15\,s}\end{subfigure}\hfill
\begin{subfigure}[t]{0.19\textwidth}\centering\includegraphics[width=\linewidth]{figures/cal_range.jpg}\caption{Saved per-joint ranges}\end{subfigure}\hfill
\begin{subfigure}[t]{0.19\textwidth}\centering\includegraphics[width=\linewidth]{figures/fail_dog.jpg}\caption{Failure case}\end{subfigure}
\caption{(a)~Plank, guided mode: visible limbs are sage (inside their angle bands) and the chip ``Not checking: left elbow, left shoulder'' names joints the camera cannot see, which are drawn faint and get no per-joint colour or cue. (b, c)~The personal profile: a 15\,s countdown and the saved per-joint ranges (the still photo yields narrow ranges). (d)~A failure shown on purpose: a Downward Dog photo is named Uttanasana (a forward fold), after which guided mode answers ``Wrong Pose''. Photos: Kennguru (a), Witold Fitz-Simon (b, c; CC BY-SA 2.5), Iveto (d); CC BY 3.0 unless noted, via Wikimedia Commons.}
\label{fig:proof}
\end{figure*}
```

### A7. Discussion subsections (open-problems recap and cost-efficiency)

```latex
\subsection{How the approach answers the open problems}
\runin{G1, evaluation.} Every reported number comes from held-out photos or videos, with a false-alarm metric, a second wild photo set and five standard baselines on the same rows. The honest outcome is mixed: the cascade removes most false alarms of the rule engine (78.3\% to 20.8\%) and holds up on wild photos, but a random forest is stronger on photos from the training sources, which a random-split study would not have revealed.
\runin{G2, temporal behaviour.} The flow check recognises held poses and separates them from transitions on videos of unseen people (78.0\% macro recall, three poses above the bar) and its input-rate requirement is measured. A controlled comparison shows that simpler sequence models are as good for held-pose recognition and at least as good on a rule-defined movement task, and a time-reversal test is at chance for every model, so neither the graph nor the frame order is shown to be necessary, whereas the depth coordinate that only the sequence input carries is shown to matter (removing it costs each of the three sequence models tested 4 to 60 points); our labels support only one named transition, so movement modelling is untested, and the flow check does not yet score smoothness, balance or momentum.
\runin{G3, personalisation.} A 15-second, vision-only range profile adapts the score without extra sensors; the mechanism behaves as designed but has not been validated with users.
\runin{G4, hidden joints.} The system gives no per-joint feedback on what it cannot see (the server's form score still uses all 15 angles), and the measured alternatives show that mirroring is better for symmetric stances and mesh recovery for legs and asymmetric poses, but the latter needs the image.
\runin{G5, generated advice.} Cues come from reviewed templates, an optional paraphrase may only rewrite them, a term screen can discard the rewrite, and repeated failures back off instead of pushing harder.
\runin{G6, deployment.} Only numbers derived from the landmarks leave the device, no extra hardware is needed, guidance is available in three languages, and a rule-engine port keeps a basic mode working offline.

\subsection{Cost-efficiency}
Recent work often raises model complexity for marginal accuracy gains. Our design spends parameters sparingly: two 0.36\,M-parameter MLPs and one 0.89\,M-parameter ST-GCN run in 324\,MB on a 2-vCPU host at 7--9\,ms per frame. The measurements show where complexity pays and where it does not. The second, small MLP (the gate) costs about one more forward pass and cuts false alarms from 81.5\% (namer alone) to 20.8\%; residual blocks add nothing over a plain MLP on public photos, and an 86\,k-parameter MLP on window statistics matches or exceeds the 0.89\,M-parameter ST-GCN at held-pose recognition while training in 6\,s instead of 290\,s per fold; and mesh recovery improves the median angle error by $2.8^\circ$ at 164\,ms per image on a CPU and needs the camera image, so we do not use it.
```

### A8. Contributions list

```latex
\runin{Contributions.}
\begin{enumerate}
\item \emph{Cue-verified supervision:} instructor videos are turned into training labels only where a speech transcript, a biomechanical rule engine and a steadiness test all agree.
\item \emph{A name-and-veto cascade} of two 3-head residual MLPs with an explicit ``not one of mine'' answer, and a controlled comparison with five standard classifiers on two held-out photo sets, including a result that goes against our own design (Section~\ref{sec:rq1}).
\item \emph{A skeleton-graph flow check} that separates held poses from transitions, with its input-rate requirement measured and a controlled comparison with four simpler sequence models and a graph-free variant on held poses and on a rule-defined movement task, which shows parity on held poses and no advantage on movement.
\item \emph{Occlusion-aware feedback} that abstains on hidden joints, compared with mirroring and mesh recovery.
\item \emph{Personal calibration and safety-screened guidance} in English, Hindi and Bengali, with the image never leaving the device.
\item \emph{Evidence on commodity hardware:} server and phone measurements and an end-to-end test on a mid-range phone, with live screenshots of the deployed interface.
\end{enumerate}
```

## Part B. Sentences of the original that do not appear unchanged in the 7-page paper

(Many were shortened or merged, not deleted; compare with the 7-page text.)

### Abstract: 4 of 6 sentences

- \begin{abstract} Self-guided yoga can cause injury, and the camera-based coaches published in 2025--2026 share open problems: accuracy is reported on random splits of small image sets, joints the camera cannot see are still judged, one body model serves everyone, generated advice is not screened, and systems either upload video or need extra hardware.
- It combines supervision from instructor videos verified by three independent signals (speech, biomechanical rules, steadiness), a name-and-veto cascade of two 0.36\,M-parameter residual MLPs that can abstain, a 0.89\,M-parameter skeleton-graph network that separates held poses from transitions, visibility-aware per-joint feedback that declines to judge hidden joints, a personal neutral-stance tolerance profile, and a safety-screened English/Hindi/Bengali guidance pipeline.
- We evaluate only on data the models never trained on.
- The cascade names the pose on 78.9\ \end{abstract}

### I. Introduction: 23 of 26 sentences

- \section{Introduction}\label{sec:intro} Yoga is practised worldwide and is increasingly learned alone, from videos and phone apps; a systematic review of published case reports documented adverse events associated with yoga \cite{cramer2013yoga}.
- A camera-based coach that tells a practitioner which joint is off, in their own language, is therefore attractive, and real-time body-landmark estimators that run on a phone \cite{bazarevsky2020blazepose,lugaresi2019mediapipe} make it technically possible.
- A wave of 2025--2026 systems has followed: sensor-augmented and IoT designs \cite{yuan2025gtanet,sathyapriya2026posture,kamble2026yogamat,saravanapandian2025mat}, a virtual-reality coach \cite{srinivasakumar2025yogavr}, edge and hybrid pipelines \cite{gadhvi2025posepilot,haldar2026framework,vallabhaneni2026hybrid}, joint-level correction from a single image \cite{chi2026sage}, an accessibility-oriented system \cite{aggarwal2026chair}, and a clinical validation of on-device pose estimation for resistance training \cite{heo2026ondevice}.
- \runin{Open problems.} Reading this literature, we identify six problems that remain open (Table~\ref{tab:related} summarises what each system reports).
- \begin{itemize}\setlength{\itemsep}{1pt}\setlength{\topsep}{2pt}
- Reviews note heterogeneous metrics and uncertain generalisability \cite{ozsezer2025review,koroglu2026review}, and typical results are measured on a random split of a small image set (for example 96.09\
- Pose transition is described as under-explored \cite{dittakavi2025pose2pose}; recurrent models appear in several systems \cite{gadhvi2025posepilot,haldar2026framework}, but their abstracts report no evaluation on videos of unseen people.
- Occlusion is a stated difficulty of the domain \cite{verma2020yoga82}, yet the yoga systems above do not describe in their abstracts how a hidden joint is scored.
- Vision--language coaching still shows substantial gaps against human coaches \cite{zuo2025formcoach}, and a system that uses a language-model voice assistant \cite{srinivasakumar2025yogavr} reports no screening of its output in its abstract.
- Systems need mats, headsets, robots or wearables \cite{kamble2026yogamat,saravanapandian2025mat,srinivasakumar2025yogavr,sathyapriya2026posture}, and none of the abstracts we read reports guidance beyond English.
- \runin{Approach and research questions.} We propose AsanaAI, a coach designed around these problems and evaluated only on data its models never trained on.
- We ask: \begin{itemize}\setlength{\itemsep}{1pt}\setlength{\topsep}{2pt}
- RQ1: Does a name-and-veto cascade of small residual MLPs name poses accurately on held-out photos while rarely naming a pose that is not in its vocabulary, compared with standard classifiers?
- \item RQ2: Does a skeleton-graph temporal network recognise held poses and separate them from transitions on videos of unseen people, what input rate does it need, and do the skeleton graph or the frame order add accuracy over simpler models, on held poses and on movement?
- \item RQ3: Is declining to give feedback on hidden joints preferable to recovering them by mirroring or by mesh recovery?
- \item RQ4: Does a personal neutral-stance tolerance profile change feedback only where intended, and can the system run on commodity hardware with acceptable latency?
- \runin{Contributions.} \begin{enumerate}
- \emph{Cue-verified supervision:} instructor videos are turned into training labels only where a speech transcript, a biomechanical rule engine and a steadiness test all agree.
- \item \emph{A name-and-veto cascade} of two 3-head residual MLPs with an explicit ``not one of mine'' answer, and a controlled comparison with five standard classifiers on two held-out photo sets, including a result that goes against our own design (Section~\ref{sec:rq1}).
- \item \emph{A skeleton-graph flow check} that separates held poses from transitions, with its input-rate requirement measured and a controlled comparison with four simpler sequence models and a graph-free variant on held poses and on a rule-defined movement task, which shows parity on held poses and no advantage on movement.
- \item \emph{Occlusion-aware feedback} that abstains on hidden joints, compared with mirroring and mesh recovery.
- \item \emph{Personal calibration and safety-screened guidance} in English, Hindi and Bengali, with the image never leaving the device.
- \item \emph{Evidence on commodity hardware:} server and phone measurements and an end-to-end test on a mid-range phone, with live screenshots of the deployed interface.

### II. Related Work: 9 of 9 sentences

- \section{Related Work}\label{sec:related} \runin{Yoga recognition and datasets.} Yoga-82 provides 82 poses with a three-level hierarchy \cite{verma2020yoga82}; 3DYoga90 adds 90 poses as RGB video and 3-D skeleton sequences \cite{kim2023yoga90}; recent classifiers report 96.09\
- \runin{Posture-feedback systems.} Table~\ref{tab:related} compares recent systems using only what their abstracts report.
- Sensor-based designs use IMUs \cite{sathyapriya2026posture}, ultrasonic sensors \cite{kamble2026yogamat} or pressure mats \cite{saravanapandian2025mat}; YogaVR adds a VR headset and a camera robot with a language-model voice assistant \cite{srinivasakumar2025yogavr}.
- Vision pipelines use recurrent temporal models \cite{gadhvi2025posepilot,haldar2026framework}, graph and temporal convolutions for sports posture \cite{yuan2025gtanet}, or a vision--IMU graph network for personalised posture identification \cite{vallabhaneni2026hybrid}; one system targets users with lower-body disabilities \cite{aggarwal2026chair}.
- For resistance training, on-device pose estimation has been validated clinically \cite{heo2026ondevice}, and a vision--language model coach shows substantial gaps against human coaches \cite{zuo2025formcoach}.
- A benchmark of correct and incorrect isometric poses provides labelled form data \cite{jaiswal2025isometric}.
- \runin{Temporal modelling and occlusion.} ST-GCN applies graph convolution over a skeleton and temporal convolution over time \cite{yan2018stgcn}; pose transition in yoga has been posed as a generation task \cite{dittakavi2025pose2pose}.
- Mesh-recovery models fit a body model \cite{loper2015smpl} and, like CLIFF \cite{li2022cliff}, can place hidden joints plausibly but need the image; we measure CLIFF against a trivial left--right mirror (Section~\ref{sec:rq3}).
- \runin{Evaluation practice.} Leakage inflates results across fields \cite{kapoor2023leakage}; selective classification gives a classifier the option to abstain \cite{geifman2017selective}, which is the role of the ``not one of mine'' veto in our cascade.

### III. Proposed Approach: 21 of 44 sentences

- From them it computes 15 joint angles (elbow, shoulder, hip, knee and ankle on each side, two trunk angles, the neck angle and two hip-abduction angles, from the 2-D coordinates) and a rolling 60-frame skeleton buffer resampled to 25\,fps.
- Three design rules follow from the open problems of Section~\ref{sec:intro}: abstain rather than guess (G1, G4), keep models small enough for a CPU (G6), and screen everything generated (G5).
- Training angles are computed exactly as at serving time (with $z$ set to zero): angles from raw 3-D coordinates differ from the served ones by a median of $14^\circ$, which would create a train/serve gap.
- The pose model maps the 15 angles through a 256-unit input layer (Linear, batch normalisation \cite{ioffe2015bn}, GELU \cite{hendrycks2016gelu}) and two residual blocks \cite{he2016resnet} to three heads (Fig.~\ref{fig:models}a): a pose head ($P$ logits), a form head (a correctness probability) and a deviation head (15 per-joint deviations).
- Two models of this architecture form a cascade.
- The \emph{namer}, trained on photos, names the pose.
- The \emph{gate}, trained on the cue-verified video table plus training photos and photos of other poses (labelled transition/unknown), answers ``is this one of my poses at all?'' and supplies the form score.
- \subsection{Joint-level feedback from angle bands}\label{sec:bands} Each of 17 poses has a table of angle bands (for Downward Dog: knee $[110^\circ,180^\circ]$, shoulder $[95^\circ,180^\circ]$, hip $[20^\circ,140^\circ]$).
- A joint's deviation is its distance in degrees outside its band, and the overlay colours each limb coral above $15^\circ$, amber above $7^\circ$ and sage otherwise.
- \subsection{Skeleton-graph flow check}\label{sec:stgcn} A 60-frame window (pelvis-centred, divided by hip width) is processed by three ST-GCN blocks \cite{yan2018stgcn}, each a graph convolution with the symmetric-normalised skeleton adjacency $\mathbf{A}_{\mathrm{norm}}=\mathbf{D}^{-1/2}(\mathbf{A}+\mathbf{I})\mathbf{D}^{-1/2}$ followed by a 9-tap temporal convolution, GELU and a residual connection (channels $3\to64\to128\to256$), global average pooling and a two-layer head that outputs eight target poses plus transition/unknown (Fig.~\ref{fig:models}b).
- The answer is shown only above a confidence of 0.70 (0.55 for child's pose); otherwise the interface reports a static check and the per-frame cascade alone names the pose and scores form.
- The model is trained on 60 consecutive native-rate frames ($\approx$2.4\,s at 25\,fps), so the browser fills a time-based buffer from every camera frame and resamples it to 25\,fps; Section~\ref{sec:rq2} measures why this matters.
- The alternatives, recovering hidden joints by mirroring or by mesh recovery, are compared in Section~\ref{sec:rq3}.
- For each joint the profile stores the observed minimum and maximum widened by $15^\circ$ (clamped to $[0^\circ,180^\circ]$) and the mean as the resting angle; it is discarded if fewer than 20 frames were captured.
- The profile stays in the browser's local storage and accompanies each request.
- On the server a joint whose angle lies inside its personal range has its deviation set to zero, and a personal form score closes the fraction of the gap to a perfect score that the forgiven deviation represents, so it is never lower than the universal score and equal to it when nothing is forgiven.
- Because the ranges are recorded while standing, the profile is a tolerance around the user's neutral stance, not a measured range of motion: in any pose it forgives a deviation whenever the joint's angle lies inside the standing range.
- A cue that is delivered without a measured improvement escalates: it first adds how many degrees off the user is, and from the third delivery it backs off (``ease out of the shape and reset; come back only as far as feels comfortable today'').
- Speech uses the browser's speech synthesis.
- \subsection{Implementation} The front end is a progressive web app; the back end is a FastAPI service on a CPU host.
- A TypeScript port of the rule engine and templates answers locally when the server is unreachable (``basic mode''); it matches the Python original on 10{,}000 generated frame cases and 2{,}500 coaching-text cases with no mismatch.

### IV. Experimental Setup: 5 of 15 sentences

- \runin{Baselines.} Five standard classifiers are trained on rows drawn from the gate model's training table (136{,}506 rows of 15 angles) with per-class caps (18{,}656 to 115{,}365 rows per method) and scored with the same code: $k$-NN ($k{=}15$, distance-weighted), an RBF SVM, logistic regression, a 300-tree random forest and a plain MLP (256--256--128, ReLU, no residual blocks or batch normalisation).
- The rule engine alone is the non-learned baseline.
- For the temporal network we compare with an LSTM, a BiLSTM with multi-head attention, a temporal CNN, an MLP on the mean and standard deviation of the window, and an ST-GCN with the skeleton graph removed (identity adjacency), all on the same three video folds with one recipe (AdamW \cite{loshchilov2019adamw}, cosine schedule, class-weighted loss, 10 epochs, at most 6{,}000 training windows per class, last epoch scored); the movement task of Section~\ref{sec:rq2} uses the same recipe with 12 epochs and at most 3{,}000 windows per class, and a single seed throughout.
- \runin{Hardware and measurement.} Server compute is timed in-process on the 2-vCPU CPU host; request latency is the round trip of 32 sequential requests from a residential connection in India; phone throughput is measured on a POCO M7 Pro 5G (MediaTek Dimensity 7025, Android 16, Chrome 154) over a USB debugging connection with the app running in its real configuration.
- For the live interface a credited Wikimedia photograph stands in for the camera, so no screenshot shows a live person.

### V. Results: 22 of 32 sentences

- \section{Results}\label{sec:results} All numbers were measured on data the models never trained on (Section~\ref{sec:setup}).
- \subsection{RQ1: naming poses on held-out photos}\label{sec:rq1} Table~\ref{tab:frame} and Fig.~\ref{fig:charts}a compare the cascade, its components and five standard classifiers on the 1{,}685 held-out public photos and on the wild set.
- \runin{Input rate.} Re-scoring a 12-video subset of the held-out videos (2{,}682 windows) while subsampling every $k$-th frame shows that the network needs windows at the rate it was trained on: macro recall is 0.82 at 25\,fps and 0.81 at 12.5\,fps, then falls to 0.51, 0.41 and 0.39 at 6.2, 3.1 and 2.1\,fps (Fig.~\ref{fig:charts}c).
- Feeding it one frame per server round trip would therefore silently destroy its accuracy, which is why the browser buffers every camera frame and resamples to 25\,fps.
- \runin{Is the skeleton graph needed?} Table~\ref{tab:seq} trains six sequence models under one recipe and scores them on the same held-out folds.
- First, the skeleton graph helps only a little over the same network without it (macro recall 86.4\ \runin{Does the network model movement?} Held-pose recognition is a static task, and the network is meant to capture how the body moves between poses, so we also tried to test movement.
- Our labels do not allow a named-transition benchmark: of the 568 consecutive hold pairs in the 24 videos, 205 are between different poses, and within 500 frames (70 transitions in 33 directional pairs) no pair occurs in three or more videos.
- We therefore built a rule-defined movement task: a window is a transition when its net angle change exceeds 15\textdegree/s and is named by the dominant pose of its first and last third, otherwise a hold or unrecognised, which gives 19 classes after dropping those with fewer than 100 windows or fewer than three videos (16 holds, generic transition, unrecognised, and one named transition, cobra pose to downward dog).
- The labels are defined by rules, so the task measures whether a model recovers rule-defined flow from the raw skeleton, not agreement with an annotator.
- \runin{Does 3D matter?} The sequence models are the only models fed the depth coordinate $z$ (the per-frame MLPs use angles computed with $z{=}0$).
- Retraining the same models with $z$ set to zero (Table~\ref{tab:z}) lowers every model on both tasks: by 20 points (temporal CNN) and 35 points (MLP) on held poses, while the ST-GCN collapses from 88.7\
- \subsection{RQ3: hidden joints}\label{sec:rq3} We hid one limb with a grey box on 70 real yoga frames in four poses (141 cases) and recovered the hidden joints in three ways, with MediaPipe on the clean frame as the reference.
- Table~\ref{tab:cliff} compares left--right mirroring with CLIFF \cite{li2022cliff}.
- Neither dominates: mirroring is better where the body is symmetric (arms, mountain, seated) and has the lowest median landmark error overall, CLIFF is better for legs, for both feet hidden and for the asymmetric Tree pose, and its median angle error is $5.8^\circ$ against $8.6^\circ$.
- But CLIFF costs 164\,ms per image on two CPU threads (18.7\,ms on a T4 GPU) and, decisively, needs the image, which the app never sends.
- We therefore keep the abstain policy: a hidden joint gets no per-joint colour or cue, and the interface says which joints are not being checked.
- Caveats: 141 cases from 70 frames, one asymmetric pose, a synthetic occluder and MediaPipe, not motion capture, as the reference.
- \runin{Personal profile.} We tested the mechanism on the deployed server with a hand-built skeleton whose two hip deviations were $56^\circ$ from their bands (universal score 0.924).
- Without a profile the response carries no personal score; a profile not containing the current angles leaves it at 0.924; one containing the left hip's angle zeroes that deviation (0.962); both hips give 1.000; the universal score never changes.
- A profile spanning $0^\circ$--$180^\circ$ for every joint also gives 1.000, which shows how much a poor profile could forgive; the profile has not been validated with users.
- \runin{Efficiency and hardware.} Table~\ref{tab:eff} lists model size and latency.
- Server compute is 7--9\,ms per frame (p95 8--11\,ms) with 324\,MB peak memory for all three networks, but the round trip from India is 0.97\,s at the median because it is dominated by the network; the interface therefore draws the skeleton locally (about 22 updates/s on the phone) and refreshes score and cue about every 1.5\,s, with the flow check and speech at about 10\,s.

### VI-VII. Limitations / Conclusion: 21 of 24 sentences

- \section{Discussion}\label{sec:discussion}
- {How the approach answers the open problems} \runin{G1, evaluation.} Every reported number comes from held-out photos or videos, with a false-alarm metric, a second wild photo set and five standard baselines on the same rows.
- The honest outcome is mixed: the cascade removes most false alarms of the rule engine (78.3\ \runin{G2, temporal behaviour.} The flow check recognises held poses and separates them from transitions on videos of unseen people (78.0\ \runin{G3, personalisation.} A 15-second, vision-only range profile adapts the score without extra sensors; the mechanism behaves as designed but has not been validated with users.
- \runin{G4, hidden joints.} The system gives no per-joint feedback on what it cannot see (the server's form score still uses all 15 angles), and the measured alternatives show that mirroring is better for symmetric stances and mesh recovery for legs and asymmetric poses, but the latter needs the image.
- \runin{G5, generated advice.} Cues come from reviewed templates, an optional paraphrase may only rewrite them, a term screen can discard the rewrite, and repeated failures back off instead of pushing harder.
- \runin{G6, deployment.} Only numbers derived from the landmarks leave the device, no extra hardware is needed, guidance is available in three languages, and a rule-engine port keeps a basic mode working offline.
- \subsection{Cost-efficiency} Recent work often raises model complexity for marginal accuracy gains.
- Our design spends parameters sparingly: two 0.36\,M-parameter MLPs and one 0.89\,M-parameter ST-GCN run in 324\,MB on a 2-vCPU host at 7--9\,ms per frame.
- The measurements show where complexity pays and where it does not.
- The second, small MLP (the gate) costs about one more forward pass and cuts false alarms from 81.5\
- \subsection{Limitations} \begin{itemize}
- \emph{No live-person accuracy study.} All end-to-end tests use photographs or recorded video; a study with practitioners and instructors is needed.
- \item \emph{The form score is not validated against human judgement.} It is checked only by a perturbation test, it is nearly blind to arm errors (0.94 to 0.92 when an elbow is broken), and the learned deviation head is close to chance (12.4\
- \emph{Weak poses.} Mountain, cobra and child's pose fail the phone photo test; the flow check reliably handles three poses and is matched by far simpler sequence models; our labels name only one transition (cobra pose to downward dog) with support in three or more videos, so movement modelling is untested; named transitions and momentum scores are not implemented.
- \item \emph{Small data.} 24 videos and public photo sets; the held-out public photos share their sources with the training photos; the wild set has 103 photos; baselines use one seed.
- \item \emph{Occlusion.} Pose naming and the server's form score can still be influenced by a hallucinated hidden joint; the mesh-recovery study is small (141 cases, one asymmetric pose, a synthetic occluder).
- \item \emph{Personal profile and safety.} The profile is not user-tested; it is recorded while standing (hidden joints included), so in every pose it forgives deviations toward the user's standing angles, and a poor stance could forgive more.
- The safety screen is a fixed term list (English plus Hindi and Bengali lists) and does not catch transliterations or paraphrases that avoid the listed terms; the Hindi and Bengali templates and term lists (except the transliterated and synonym entries) were checked by one native speaker of both languages on the team and have not had an independent review by instructors.
- \item \emph{Latency and hardware.} The round trip is about 1\,s from India because it is network-dominated; one phone model was tested.
- The system is not a medical device and no injury outcome was studied.
- \subsection{Future work} (i)~A live user study in which instructors rate form, producing the labelled good/bad-form data the form head lacks, in the manner of recent isometric-pose benchmarks \cite{jaiswal2025isometric}; (ii)~a tree--network ensemble for naming, since the two families win on different sources; (iii)~on-device inference of the 0.36\,M-parameter MLPs, which would remove the round trip; (iv)~hand-set bands for Tree and Lunge; (v)~flow scores (smoothness, balance, momentum) and named transitions, the tasks on which a temporal model must prove its value over static statistics; (vi)~retraining the form head with arm perturbations; (vii)~viewpoint-robust features and a larger pose vocabulary; (viii)~opt-in server-side mesh recovery with explicit image consent.

Total: 105 sentences.
