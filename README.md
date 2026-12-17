# Ticket Router

Train a small text classifier on support examples and route a new ticket with multinomial Naive Bayes.

**NATURAL LANGUAGE PROCESSING** · Vanilla JavaScript · Local processing · No dependencies

**[Launch interactive demo ↗](https://jadon0509.github.io/Ticket-Router-Lab/)**

## Run offline

Download [index.html](index.html) using GitHub's Download raw file button and open it in a modern browser. The sample runs immediately. Edit the input and click **Run analysis**. **Reset sample** restores the example.

First line = incoming ticket. Each training row uses category | message.

```text
refund for duplicate payment
billing | payment failed on renewal
billing | duplicate payment refund
access | reset my password
access | login failed again
delivery | delayed order tracking
delivery | order never arrived
```

## Design and trade-offs

Token counts use add-one smoothing and empirical category priors. Scores are normalized in log space. Unknown words are ignored and a ticket with no known tokens is deferred. Tiny training sets give unreliable confidence estimates.

The pure function `analyze(input)` returns a headline, an interpretation and a list of labelled results. The UI renders user values with text nodes. Data stays in memory in this tab. Use synthetic examples for evaluation.

## Verify

Click **Run self-tests**. The following cases are embedded in the page.

| Input | Expected headline |
| --- | --- |
| hi<br>a&#124;hi<br>b&#124;bye | a |
| new<br>a&#124;hi<br>b&#124;bye | Manual review |
| hi<br>a&#124;hi | Input rejected |

[Harshit Singh Jadon](https://www.linkedin.com/in/jadon-harshit-singh) · [Portfolio](https://jadon0509.github.io/)
