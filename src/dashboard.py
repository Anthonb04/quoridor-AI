"""
Terminal Dashboard for Quoridor AlphaZero Self-Play & Training.
Provides in-place live updating ANSI rendering for interactive terminals (tty)
and clean, periodic line logging for non-interactive log files (nohup / redirects).
Dynamically adapts layout for compact IDE terminal panes.
"""

import sys
import time
import shutil


def render_progress_bar(current, total, width=10, include_pct=True):
    """Renders a text progress bar: [████████░░░░]"""
    if total <= 0:
        pct = 0.0
    else:
        pct = min(1.0, max(0.0, current / total))
    filled = int(round(width * pct))
    bar = "█" * filled + "░" * (width - filled)
    if include_pct:
        return f"[{bar}] {current:2d}/{total:2d} ({pct * 100:5.1f}%)"
    else:
        return f"[{bar}] {current:2d}/{total:2d}"


class GenerationDashboard:
    """
    Manages and renders the multi-phase terminal dashboard for a single training generation:
    1. Self-Play data collection (worker-by-worker live turns + P1/P2/Draw stats + spinner)
    2. Neural network supervised training (loss per epoch)
    3. Two-stage model evaluation (Baseline & Champion results)
    """
    BOX_WIDTH = 76
    SPINNER_FRAMES = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]

    def __init__(self, generation, total_generations, total_games, num_workers, worker_games):
        self.generation = generation
        self.total_generations = total_generations
        self.total_games = total_games
        self.num_workers = num_workers
        self.worker_games = list(worker_games)
        self.worker_current = [0] * num_workers
        self.worker_match = [1] * num_workers
        self.worker_turns = [0] * num_workers
        self.worker_errors = [None] * num_workers

        self.is_tty = sys.stdout.isatty()

        # Match statistics
        self.p1_wins = 0
        self.p2_wins = 0
        self.draws = 0

        # Timing & Animation
        self.start_time = time.time()
        self.self_play_end_time = None
        self.spinner_idx = 0
        self.last_tick_time = self.start_time
        self.last_render_time = 0

        # Phases
        self.phase = "self_play"  # self_play -> training -> eval_baseline -> eval_champion -> complete
        self.training_epochs = []
        self.baseline_results = None
        self.champion_results = None
        self.final_status = None
        self.backup_path = None
        self.total_samples = 0

        # Rendering state
        self.lines_rendered = 0
        self.last_log_time = 0
        self.last_log_completed = -1

        # Initial render
        self.render()

    def update_worker_turn(self, worker_id, current_match, total_matches, turn):
        """Streams live turn progress from a worker while playing a match."""
        if 0 <= worker_id < self.num_workers:
            self.worker_match[worker_id] = current_match
            self.worker_turns[worker_id] = turn
        self.render()

    def update_self_play(self, worker_id, current_game, total_games, winner_val):
        """
        Updates a worker's game completion and increments match outcome statistics.
        winner_val: 1 = Player 1, 2 = Player 2, 0 = Draw
        """
        if 0 <= worker_id < self.num_workers:
            self.worker_current[worker_id] = current_game
            self.worker_turns[worker_id] = 0
            if current_game < self.worker_games[worker_id]:
                self.worker_match[worker_id] = current_game + 1

        if winner_val == 1:
            self.p1_wins += 1
        elif winner_val == 2:
            self.p2_wins += 1
        else:
            self.draws += 1

        self.render()

    def set_worker_error(self, worker_id, error_msg):
        """Records an error message for a worker."""
        if 0 <= worker_id < self.num_workers:
            self.worker_errors[worker_id] = str(error_msg)
        self.render()

    def tick(self):
        """Advances the spinner animation and updates elapsed time smoothly."""
        now = time.time()
        if now - self.last_tick_time >= 0.2:
            self.spinner_idx = (self.spinner_idx + 1) % len(self.SPINNER_FRAMES)
            self.last_tick_time = now
            if self.is_tty and self.phase == "self_play":
                self.render()

    def finish_self_play(self, total_samples):
        """Marks the self-play phase as complete."""
        self.self_play_end_time = time.time()
        self.total_samples = total_samples
        for i in range(self.num_workers):
            self.worker_current[i] = self.worker_games[i]
            self.worker_turns[i] = 0
        self.phase = "training"
        self.render(force_non_tty=True)

    def update_training_epoch(self, epoch, total_epochs, total_loss, policy_loss, value_loss):
        """Records a completed training epoch."""
        self.phase = "training"
        self.training_epochs.append({
            'epoch': epoch,
            'total_epochs': total_epochs,
            'loss': total_loss,
            'policy_loss': policy_loss,
            'value_loss': value_loss
        })
        self.render(force_non_tty=True)

    def start_baseline_eval(self, baseline_name, games):
        """Marks the start of the baseline evaluation phase."""
        self.phase = "eval_baseline"
        self.baseline_results = {
            'name': baseline_name,
            'games': games,
            'status': 'In Progress...'
        }
        self.render(force_non_tty=True)

    def update_baseline_eval(self, wins, losses, draws, points, games, passed):
        """Records the outcome of the baseline evaluation."""
        self.baseline_results = {
            'wins': wins,
            'losses': losses,
            'draws': draws,
            'points': points,
            'games': games,
            'passed': passed,
            'status': 'PASSED' if passed else 'FAILED'
        }
        self.render(force_non_tty=True)

    def start_champion_eval(self, games):
        """Marks the start of the champion evaluation phase."""
        self.phase = "eval_champion"
        self.champion_results = {
            'games': games,
            'status': 'In Progress...'
        }
        self.render(force_non_tty=True)

    def update_champion_eval(self, wins, losses, draws, points, games, accepted):
        """Records the outcome of the champion evaluation."""
        self.champion_results = {
            'wins': wins,
            'losses': losses,
            'draws': draws,
            'points': points,
            'games': games,
            'accepted': accepted,
            'status': 'ACCEPTED' if accepted else 'REJECTED'
        }
        self.render(force_non_tty=True)

    def finish_generation(self, status, backup_path=None, checkpoint_path=None):
        """
        Freezes the dashboard in place, prints a final summary block,
        and leaves cursor at the start of the next line so the next generation
        appears below it.
        """
        self.phase = "complete"
        self.final_status = status
        self.backup_path = backup_path or checkpoint_path
        self.render(force_non_tty=True)
        # Advance cursor past the completed dashboard and reset lines_rendered
        sys.stdout.write("\n")
        sys.stdout.flush()
        self.lines_rendered = 0

    def _build_lines(self):
        """Constructs the dashboard text lines adapting to terminal dimensions."""
        W = self.BOX_WIDTH
        lines = []
        bar_line = "─" * (W - 2)

        # Detect terminal dimensions
        term_cols, term_rows = shutil.get_terminal_size(fallback=(80, 24))
        compact_mode = (term_rows < 24)

        # Header with animated spinner and live elapsed timer
        elapsed = time.time() - self.start_time
        el_m = int(elapsed // 60)
        el_s = int(elapsed % 60)
        spinner = self.SPINNER_FRAMES[self.spinner_idx] if self.phase == "self_play" else "✓"

        lines.append(f"┌{bar_line}┐")
        title = f"  GEN {self.generation}/{self.total_generations} {spinner} Elapsed: {el_m:02d}m {el_s:02d}s — ALPHA ZERO DASHBOARD"
        lines.append(f"│{title.ljust(W - 2)[:W - 2]}│")
        lines.append(f"├{bar_line}┤")

        # Phase 1: Self-play Workers
        completed_games = sum(self.worker_current)
        if completed_games > 0 and completed_games < self.total_games:
            rate = completed_games / elapsed
            rem_sec = (self.total_games - completed_games) / rate if rate > 0 else 0
            eta_str = f"~{int(rem_sec // 60):02d}m {int(rem_sec % 60):02d}s"
        elif completed_games >= self.total_games:
            eta_str = "Done"
        else:
            eta_str = "Calculating..."

        subtitle = f"  Phase 1: Self-Play Data Collection ({completed_games}/{self.total_games} Games | ETA: {eta_str})"
        lines.append(f"│{subtitle.ljust(W - 2)[:W - 2]}│")

        if compact_mode:
            # 2-column compact worker view to fit perfectly in IDE terminal panes (< 24 rows)
            for i in range(0, self.num_workers, 2):
                w1 = i
                w2 = i + 1 if i + 1 < self.num_workers else None

                def fmt_worker_col(wid):
                    curr = self.worker_current[wid]
                    tot = self.worker_games[wid]
                    turn = self.worker_turns[wid]
                    err = self.worker_errors[wid]

                    if err:
                        return f"Worker {wid:02d}: ERROR: {err[:14]}"
                    if curr >= tot:
                        return f"Worker {wid:02d}: [██████] Done ({tot:2d}/{tot:2d})"
                    pbar = render_progress_bar(curr, tot, width=6, include_pct=False)
                    return f"Worker {wid:02d}: {pbar} (T{turn:02d})"

                col1 = fmt_worker_col(w1)
                if w2 is not None:
                    col2 = fmt_worker_col(w2)
                    row = f"  {col1.ljust(34)} │ {col2.ljust(34)}"
                else:
                    row = f"  {col1.ljust(34)} │"
                lines.append(f"│{row.ljust(W - 2)[:W - 2]}│")
        else:
            # Full single-column worker view for standard/large terminals
            for wid in range(self.num_workers):
                curr = self.worker_current[wid]
                tot = self.worker_games[wid]
                match_num = self.worker_match[wid]
                turn = self.worker_turns[wid]
                err = self.worker_errors[wid]

                pbar = render_progress_bar(curr, tot, width=10, include_pct=True)
                if err:
                    status_str = f"ERROR: {err[:35]}"
                elif curr >= tot:
                    status_str = "Finished"
                else:
                    status_str = f"Playing Match {match_num:2d}/{tot:2d} (Turn {turn:02d})"
                row = f"  Worker {wid:02d}: {pbar} | {status_str}"
                lines.append(f"│{row.ljust(W - 2)[:W - 2]}│")

        # Footer stats
        lines.append(f"├{bar_line}┤")
        p1_pct = (self.p1_wins / completed_games * 100) if completed_games else 0.0
        p2_pct = (self.p2_wins / completed_games * 100) if completed_games else 0.0
        dr_pct = (self.draws / completed_games * 100) if completed_games else 0.0
        stats_line = f"  Match Outcomes: P1: {self.p1_wins} ({p1_pct:.1f}%) | P2: {self.p2_wins} ({p2_pct:.1f}%) | Draws: {self.draws} ({dr_pct:.1f}%)"
        lines.append(f"│{stats_line.ljust(W - 2)[:W - 2]}│")

        # Phase 2: Neural Network Training (if started or completed)
        if self.training_epochs or self.phase in ("training", "eval_baseline", "eval_champion", "complete"):
            lines.append(f"├{bar_line}┤")
            lines.append(f"│  Phase 2: Neural Network Supervised Training".ljust(W - 1) + "│")
            if not self.training_epochs:
                lines.append(f"│    Optimizing model weights on replay buffer...".ljust(W - 1) + "│")
            for ep in self.training_epochs:
                ep_str = f"    Epoch {ep['epoch']}/{ep['total_epochs']}: Loss = {ep['loss']:.4f} (Pol: {ep['policy_loss']:.4f}, Val: {ep['value_loss']:.4f})"
                lines.append(f"│{ep_str.ljust(W - 2)[:W - 2]}│")

        # Phase 3: Model Gating Evaluations (if started or completed)
        if self.baseline_results or self.champion_results:
            lines.append(f"├{bar_line}┤")
            lines.append(f"│  Phase 3: Two-Stage Champion Gating Evaluation".ljust(W - 1) + "│")

            if self.baseline_results:
                if 'points' in self.baseline_results:
                    b_str = (
                        f"    Stage 1 (vs TryToBeSmart): {self.baseline_results['points']:.1f}/{self.baseline_results['games']} pts "
                        f"[{self.baseline_results['wins']}W-{self.baseline_results['losses']}L-{self.baseline_results['draws']}D] "
                        f"-> {self.baseline_results['status']}"
                    )
                else:
                    b_str = f"    Stage 1 (vs TryToBeSmart): Evaluating {self.baseline_results['games']} matches..."
                lines.append(f"│{b_str.ljust(W - 2)[:W - 2]}│")

            if self.champion_results:
                if 'points' in self.champion_results:
                    c_str = (
                        f"    Stage 2 (vs Previous Champ): {self.champion_results['points']:.1f}/{self.champion_results['games']} pts "
                        f"[{self.champion_results['wins']}W-{self.champion_results['losses']}L-{self.champion_results['draws']}D] "
                        f"-> {self.champion_results['status']}"
                    )
                else:
                    c_str = f"    Stage 2 (vs Previous Champ): Evaluating {self.champion_results['games']} matches..."
                lines.append(f"│{c_str.ljust(W - 2)[:W - 2]}│")

        # Phase 4: Final Status & Backups
        if self.final_status is not None:
            lines.append(f"├{bar_line}┤")
            is_acc = "Accepted" in self.final_status
            res_str = f"  Generation Result: {'ACCEPTED (Crowned Champion)' if is_acc else 'REJECTED (Kept Old Champion)'}"
            lines.append(f"│{res_str.ljust(W - 2)[:W - 2]}│")
            if self.backup_path:
                bk_str = f"  Checkpoint: {self.backup_path}"
                lines.append(f"│{bk_str.ljust(W - 2)[:W - 2]}│")

        lines.append(f"└{bar_line}┘")
        return lines

    def render(self, force_non_tty=False):
        """Renders the dashboard to stdout."""
        lines = self._build_lines()

        if self.is_tty:
            # Interactive terminal: move cursor up and redraw in-place
            output = ""
            if self.lines_rendered > 0:
                output += f"\033[{self.lines_rendered}A"
            for line in lines:
                output += f"\r\033[K{line}\n"
            sys.stdout.write(output)
            sys.stdout.flush()
            self.lines_rendered = len(lines)
        else:
            # Non-interactive terminal (nohup / redirected log file):
            # Print periodic clean lines without ANSI escape hopping
            now = time.time()
            completed = sum(self.worker_current)
            should_log = (
                force_non_tty
                or (now - self.last_log_time >= 15.0)
                or (completed == self.total_games and self.last_log_completed != completed)
            )
            if should_log:
                elapsed = now - self.start_time
                el_m = int(elapsed // 60)
                el_s = int(elapsed % 60)
                time_tag = f"{el_m:02d}m{el_s:02d}s"

                if self.phase == "self_play":
                    p1_pct = (self.p1_wins / completed * 100) if completed else 0.0
                    p2_pct = (self.p2_wins / completed * 100) if completed else 0.0
                    dr_pct = (self.draws / completed * 100) if completed else 0.0
                    turn_samples = " ".join([f"W{wid}:T{self.worker_turns[wid]}" for wid in range(min(5, self.num_workers))])
                    print(f"[Gen {self.generation} | {time_tag}] Self-Play: {completed}/{self.total_games} games ({completed/self.total_games*100:.1f}%) | {turn_samples} | P1: {self.p1_wins} ({p1_pct:.1f}%) | P2: {self.p2_wins} ({p2_pct:.1f}%) | Draws: {self.draws} ({dr_pct:.1f}%)", flush=True)
                elif self.phase == "training" and self.training_epochs:
                    last_ep = self.training_epochs[-1]
                    print(f"[Gen {self.generation} | {time_tag}] Training Epoch {last_ep['epoch']}/{last_ep['total_epochs']}: Loss={last_ep['loss']:.4f} (Pol={last_ep['policy_loss']:.4f}, Val={last_ep['value_loss']:.4f})", flush=True)
                elif self.phase == "eval_baseline" and self.baseline_results:
                    print(f"[Gen {self.generation} | {time_tag}] Baseline Eval: {self.baseline_results.get('status', 'Running')}", flush=True)
                elif self.phase == "eval_champion" and self.champion_results:
                    print(f"[Gen {self.generation} | {time_tag}] Champion Eval: {self.champion_results.get('status', 'Running')}", flush=True)
                elif self.phase == "complete":
                    print(f"[Gen {self.generation} | {time_tag}] Complete: {self.final_status}", flush=True)

                self.last_log_time = now
                self.last_log_completed = completed
