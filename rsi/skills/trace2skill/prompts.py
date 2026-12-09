"""SWE report prompts with optional repository-specific L2 extraction."""

# Appended to the editor prompts RSI actually sends. The vendored templates stay
# checksum-locked. Their few-shot example is a short SKILL.md append, and the
# "extract into references" warning appears only after SKILL.md exceeds 450 lines.
EDITOR_REFERENCE_PLACEMENT = """## RSI reference placement

A reusable lesson about one topic (an error class, library, test framework, or tool) does not stay only in SKILL.md, and you do not wait for a line-limit warning.
In that same patch do both:
1. "create" references/<topic>.md containing the conditions, steps, exceptions, and examples. The filename is ASCII letters, digits, underscores, hyphens, or dots, and ends in .md.
2. Edit SKILL.md with one short sentence saying when to read it. The edit content must contain the exact path references/<topic>.md.
A universal one-line workflow warning stays in SKILL.md. A create without that exact path in another edit of the same patch is discarded, so never emit only one side of the pair.
"""

# The numbered steps and paragraphs directly under the top-level SKILL.md heading are
# injected into every task, unranked. Only top-level bullets and content under a
# subheading are ranked by retrieval, so a lesson nested under a step is never ranked.
EDITOR_EXPERIENCE_PLACEMENT = """## RSI experience placement

The paragraphs and numbered steps directly under the top-level heading of SKILL.md are the fixed procedure. They are shown on every task without ranking. Lessons placed there cannot be selected or filtered by relevance.
- Never add, rewrite, or nest bullets under numbered steps for a new lesson, and never add a new numbered step for one.
- Write each new lesson as one top-level bullet, starting at column 0, in the form "- **Short title:** when <condition>, do <action>."
- Use append_to_section with target_section "## Common Fix Pitfalls". If that section does not exist, use add_section with target_section "## Common Fix Pitfalls" and after_section set to the top-level heading. Put the heading only in target_section, never in content.
- Change a numbered step only when the evidence shows the step itself is wrong for every task, and keep that change to the step's own sentence.
"""
EDITOR_DELETION_POLICY = """## RSI deletion policy

Delete only what you can name precisely. Two removals exist:
- delete_text: remove one exact piece of text (a bullet, a paragraph, a duplicate line, or a link line). Put its exact text in old_text. Set "all": true only when every occurrence should go; otherwise the last duplicate is removed. Use this for duplicates, stale one-line warnings, and repeated links.
- delete_section: remove a whole Markdown section. target_section must be the exact heading line, starting with its # characters (for example "## Deprecated Output Pipelines"). A bullet, a paragraph, frontmatter, or a file body is never a section and will be refused.
Never delete a section only to remove one duplicated bullet, paragraph or link inside it; use delete_text or replace_in_section for that. A section delete removes the heading and every line until the next heading of the same or a higher level, so state in "reason" why the whole section is obsolete. If the identical content already exists, do not add it again.
"""

EDITOR_PROTECTED_BLOCKS = """## RSI protected experience blocks

A list item that contains `rsi-protected-mark:` is a verified mechanism block.
Do not change its title, rewrite its body, split the item, merge it into another item, or delete it.
The program writes that item back verbatim.
"""

SOLVER_PERSPECTIVE_CONSTRAINTS = """## Important Perspective Constraints (MANDATORY)

When writing both Failure Cause Items and Failure Memory Items:

- Write strictly from the perspective of the target solver agent inside `/testbed`.
- The solver agent ONLY has shell commands inside `/testbed`, the task prompt, the repository's visible files and tests, and `/opt/rsi-skills/` (the Skill and its fixed helper scripts).
- The solver agent does NOT have access to Trace2Skill analysis tools (`read_evidence`, `read_source`, `run_probe`, `evaluate_diagnostic_patch`), the formal SWE-bench evaluator, hidden evaluation test patches/assertions, or `ACTION: TASK_COMPLETE`.
- Treat lack of access to the formal evaluator or hidden evaluation tests as a NON-error.
- NEVER mention, cite, or recommend `read_evidence`, `read_source`, `run_probe`, `evaluate_diagnostic_patch`, `ACTION: TASK_COMPLETE`, or running the formal evaluator / inspecting hidden evaluation tests in Failure Cause Items or Failure Memory Items. Express every investigation, edit, and verification lesson strictly in terms of normal shell commands and visible repository tools (e.g., `pytest`, `python`, `git diff`, standard file edits).

Your goal is to identify what the solver agent should *learn to remember* in order to avoid similar failures in the future.

"""

EDITOR_SOLVER_BOUNDARY = """## RSI solver tool boundary

The Skill is read by the target solver agent in `/testbed`, which ONLY has bash commands, visible repository files/tests, and `/opt/rsi-skills/scripts/`.
- NEVER write Trace2Skill analysis-only tool names (`read_evidence`, `read_source`, `run_probe`, `evaluate_diagnostic_patch`) or `ACTION: TASK_COMPLETE` into SKILL.md or references/*.md.
- NEVER instruct the solver to run a formal SWE-bench evaluator or read hidden evaluation tests it cannot access.
- If an input experience item mentions any analyzer-only tool or hidden evaluator, strip that reference or rewrite the underlying engineering lesson using normal shell/repository actions (such as targeted `pytest`, minimal local Python reproduction scripts, and standard file edits).
"""


from rsi.skills.trace2skill.upstream import SOURCE


_SPECIFIC_LESSONS = """
Extract separate memory items for independently useful repository mechanisms, even from one patch.
A narrow skill for a particular function, argument, version or control path is valuable. Name the
exact source symbol, observable trigger, corrective action and a focused check when supported.
Keep prerequisites together. Do not generalize away distinguishing details or impose a quota.
Write the symptom in Description and the concrete fix and verification in Content. Do not include
private grading details, reference patches, hidden test identifiers or analyzer-only operations.
"""


def analysis_prompt(success, *, specific=False):
    folder = SOURCE / 'analysis'
    if success:
        base = (folder / 'success_analysis_system_llm.txt').read_text(encoding='utf-8').replace(
            'spreadsheet manipulation tasks', 'software repository tasks')
        if specific:
            # Keep the upstream parser's headings while using repository-level extraction rules.
            outline = base.split('# Output Requirements', 1)[1].split('Constraints:', 1)[0]
            item_format = base.split('Output Format (STRICT):', 1)[1]
            base = ('Analyze this successful software-repository trajectory. Produce a lean solution '
                    'path grounded in observed steps, then extract memory items for future changes '
                    'in the same repository.\n' + _SPECIFIC_LESSONS + '\n# Output Requirements'
                    + outline + 'Output Format (STRICT):' + item_format)
            base = base.replace('<One-sentence summary of the insight>', '<Observable trigger with symbol cues>')
            base = base.replace('<1–3 sentences describing the strategy or insight and why it was effective>',
                                '<Concrete action, boundary and check>')
        return (base.rstrip() + '\n\n'
                'Write all lessons strictly from the perspective of the target solver agent in `/testbed`. '
                'Never mention Trace2Skill analysis-only tools (`read_evidence`, `read_source`, `run_probe`, '
                '`evaluate_diagnostic_patch`), `ACTION: TASK_COMPLETE`, or hidden evaluator access.\n')
    original = (folder / 'error_analysis_system.txt').read_text(encoding='utf-8')
    # Keep the official report-writing instructions and item format. The original
    # spreadsheet workspace/tool instructions cannot operate on a SWE repository.
    start = original.index('Section 1:') if 'Section 1:' in original else original.index('## OUTPUT FORMAT')
    end = original.index('Your working_directory:')
    report = original[start:end]
    a = report.find('## Important Perspective Constraints')
    b = report.find('## OUTPUT FORMAT')
    if 0 <= a < b:
        report = report[:a] + SOLVER_PERSPECTIVE_CONSTRAINTS + report[b:]
    else:
        report = SOLVER_PERSPECTIVE_CONSTRAINTS + report
    if specific:
        before, _, after = report.partition('Section 2: Failure Memory Items')
        report = (before + 'Section 2: Failure Memory Items\n' + _SPECIFIC_LESSONS
                  + '\n' + SOLVER_PERSPECTIVE_CONSTRAINTS + '## OUTPUT FORMAT'
                  + after.split('## OUTPUT FORMAT', 1)[1])
    return ('Analyze the supplied failed software-repository trajectory and formal test feedback. '
            'Use the supplied read_evidence, read_source and run_probe tools to investigate. '
            'Use run_probe to apply a minimal diagnostic fix in the disposable repository, then call '
            'evaluate_diagnostic_patch for formal SWE-bench evaluation. A local command exit code or '
            'a PASS claim in prose is not formal verification. If evaluation fails, use its feedback '
            'to continue investigating within the turn budget. Changes after PASS require re-evaluation. '
            'No reference patch or spreadsheet artifacts are available. Produce the official '
            'Failure Cause Items and Failure Memory Items report below. Write the complete report '
            'before a standalone ACTION: TASK_COMPLETE line; do not replace the report with the signal.\n' + report)
