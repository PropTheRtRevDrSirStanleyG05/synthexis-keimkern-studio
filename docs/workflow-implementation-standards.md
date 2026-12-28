# Workflow implementation standards

These sources govern workflow tools and native UI changes in the Craft Anything Harness. They are implementation constraints, not claims that a feature exists.

## Accessibility

Use keyboard-operable controls in visual order, real egui focus, translated accessible names that begin with visible labels, and exposed state/value. Announce asynchronous status changes through a live region, provide visible focus and readable contrast, and keep drawn content in the accessibility tree. Tests for changed keyboard navigation, focus, or announcements should drive the UI by keyboard and inspect its accessibility tree; keep the built-in accessible-name check enabled.

Source: [Craft accessibility standard](https://github.com/storytold/craft-contrib/blob/main/standards/accessibility.md)

## Naming

Use descriptive names in our own words for visible features. Compatibility names (such as language, format, protocol, or API names) are allowed when factual. Check new user-visible names against the project's trademark references and record the sources and decision in the feature-naming record; an uncertain name should be replaced with a plain descriptive alternative.

Source: [Craft naming standard](https://github.com/storytold/craft-contrib/blob/main/standards/naming.md)

## Tests

Keep tests that protect a concrete behavioral invariant and would catch a plausible regression no other test catches. Prefer behavior assertions over wiring or constants. Place crate integration tests in one binary per crate (`tests/it/main.rs`); never delete, weaken, ignore, or skip tests to make checks pass. Run the relevant crate checks and report only what actually ran.

Source: [Craft testing standard](https://github.com/storytold/craft-contrib/blob/main/standards/testing.md)
