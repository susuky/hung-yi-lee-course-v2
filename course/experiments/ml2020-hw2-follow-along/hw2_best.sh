#!/usr/bin/env bash
python ml2020_hw2_follow_along.py fit-predict --method logistic --features "$3" --labels "$4" --test "$5" --output "$6" --regularization 0.01
