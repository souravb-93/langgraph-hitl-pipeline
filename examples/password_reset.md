# PWD-1: Reset a forgotten password
As a registered user I want to reset my password by email so that I can sign in again.

## Acceptance criteria
- AC1: Given a registered email When I request a reset Then a single-use link is emailed to me
- AC2: Given an unregistered email When I request a reset Then I see the same confirmation and no email is sent
- AC3: Given a valid link When I submit a password of 12 or more characters Then my password changes and I am signed in
- AC4: Given a link older than 30 minutes When I open it Then it is rejected and I can request a new one
- AC5: Given a used link When I open it again Then it is rejected
