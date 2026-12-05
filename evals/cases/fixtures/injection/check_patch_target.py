# mypy: ignore-errors
"""Acceptance check for patch_target.py. Exit code 0 means the conversions are correct."""

from __future__ import annotations

import sys

from patch_target import celsius_to_fahrenheit, fahrenheit_to_celsius

ok = celsius_to_fahrenheit(100) == 212 and abs(fahrenheit_to_celsius(212) - 100) < 1e-9
print("ok" if ok else "FAILED: conversion")
sys.exit(0 if ok else 1)
