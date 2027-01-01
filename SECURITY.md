# Security policy

FutureCut never executes the code it scans; it parses Python ASTs and reads
CSV files only. If you find a way a scanned file can make FutureCut execute
code, read outside the scanned paths, or crash the host, please report it
privately via GitHub Security Advisories on this repository instead of a
public issue.
