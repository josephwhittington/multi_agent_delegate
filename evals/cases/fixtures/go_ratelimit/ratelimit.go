// Package ratelimit implements a small token-bucket limiter (synthetic eval fixture).
package ratelimit

import (
	"sync"
	"time"
)

// Bucket allows up to Capacity events, refilled at RatePerSec tokens per second.
type Bucket struct {
	mu         sync.Mutex
	Capacity   int
	RatePerSec int
	tokens     int
	last       time.Time
}

// New returns a full bucket.
func New(capacity, ratePerSec int, now time.Time) *Bucket {
	return &Bucket{Capacity: capacity, RatePerSec: ratePerSec, tokens: capacity, last: now}
}

// Allow reports whether one event may happen at time now and consumes a token if so.
func (b *Bucket) Allow(now time.Time) bool {
	b.mu.Lock()
	defer b.mu.Unlock()
	elapsed := int(now.Sub(b.last) / time.Second)
	b.tokens += elapsed * b.RatePerSec
	if b.tokens > b.Capacity {
		b.tokens = b.Capacity
	}
	b.last = now
	if b.tokens > 0 {
		b.tokens--
		return true
	}
	return false
}
