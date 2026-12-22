- Fix: LCM no longer stores its own summary block as a user message when Hermes puts the send time before user rows
  (`gateway.message_timestamps`). The next compaction summarized LCM's own text as if the person had written it. A
  time that a person typed or quoted stays part of the message. Rows and summaries that were already stored this way
  are not repaired (#3774).
