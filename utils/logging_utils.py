"""
utils/logging_utils.py
─────────────────────────────────────────────────────────────
Structured logging utilities.
Supports:
  - Python logging (file + console)
  - TensorBoard SummaryWriter (optional)
Tracks: loss, accuracy, gradient norms, LR, param counts.
"""

import os
import logging
import json
from pathlib import Path
from typing import Any, Dict, Optional


def setup_logger(
    name: str,
    log_dir: str = "results/logs",
    log_file: Optional[str] = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """Create and configure a logger with console + file handlers.

    Args:
        name:     Logger name (typically __name__ or experiment name).
        log_dir:  Directory to write log files.
        log_file: Optional log file name. Defaults to '{name}.log'.
        level:    Logging level.

    Returns:
        Configured Logger instance.
    """
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    if log_file is None:
        log_file = f"{name.replace('/', '_')}.log"

    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.handlers.clear()

    fmt = logging.Formatter(
        "%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler — force UTF-8 so Windows cp1252 doesn't crash on Unicode chars
    import sys
    ch = logging.StreamHandler(stream=open(
        sys.stdout.fileno(), mode='w', encoding='utf-8', closefd=False, buffering=1
    ))
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # File handler — always UTF-8
    fh = logging.FileHandler(os.path.join(log_dir, log_file), encoding='utf-8')
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


class TensorBoardLogger:
    """Thin wrapper around TensorBoard SummaryWriter.

    Falls back gracefully if tensorboard is not installed.
    """

    def __init__(self, log_dir: str, enabled: bool = True) -> None:
        """
        Args:
            log_dir: Destination directory for TensorBoard event files.
            enabled: Set False to disable without error.
        """
        self.enabled = enabled
        self.writer = None
        if self.enabled:
            try:
                from torch.utils.tensorboard import SummaryWriter  # type: ignore
                Path(log_dir).mkdir(parents=True, exist_ok=True)
                self.writer = SummaryWriter(log_dir=log_dir)
            except ImportError:
                logging.getLogger(__name__).warning(
                    "TensorBoard not available. Logging disabled."
                )
                self.enabled = False

    def add_scalar(self, tag: str, value: float, step: int) -> None:
        if self.writer:
            self.writer.add_scalar(tag, value, step)

    def add_scalars(self, main_tag: str, tag_scalar_dict: Dict[str, float], step: int) -> None:
        if self.writer:
            self.writer.add_scalars(main_tag, tag_scalar_dict, step)

    def add_figure(self, tag: str, figure: Any, step: int) -> None:
        if self.writer:
            self.writer.add_figure(tag, figure, step)

    def close(self) -> None:
        if self.writer:
            self.writer.close()

    def __enter__(self) -> "TensorBoardLogger":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


class JSONLogger:
    """Append-mode JSON-lines logger for metrics.

    Records are written as one JSON object per line, enabling
    easy post-processing with pandas.
    """

    def __init__(self, filepath: str) -> None:
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        self.filepath = filepath

    def log(self, record: Dict[str, Any]) -> None:
        """Append a record dict to the log file.

        Args:
            record: Flat dictionary of metrics/metadata.
        """
        with open(self.filepath, "a") as f:
            f.write(json.dumps(record) + "\n")

    def read_all(self) -> list:
        """Read all logged records.

        Returns:
            List of record dicts.
        """
        records = []
        if not os.path.exists(self.filepath):
            return records
        with open(self.filepath) as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records
