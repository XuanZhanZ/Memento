"""Shared configuration and input utilities for DiT workers."""
import os,sys,json,subprocess,time
from pathlib import Path
from memento_runtime import read_manifest,save_json,probe_gpu

ROOT=Path(os.environ['MEMENTO_RUN_ROOT'])
MODEL=Path(os.environ['MEMENTO_MODEL_DIR'])
DATA=Path(os.environ['MEMENTO_DATA'])
def save(path,obj):return save_json(path,obj)
def probe(own=False):return probe_gpu(allow_own=own)
def samples():return read_manifest(DATA)
