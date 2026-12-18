# PAY-7: Transfer money between my accounts
As a customer I want to move money between my own accounts so that I can manage my balances.

## Acceptance criteria
- AC1: Given enough balance When I transfer an amount Then the source decreases and the target increases by the same amount
- AC2: Given an amount above my balance When I transfer Then it is refused and no balance changes
- AC3: Given an amount of zero or less When I transfer Then it is refused with a clear message
- AC4: Given a transfer above 10,000 When I confirm Then I must enter a one-time code
