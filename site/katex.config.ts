// The course's own KaTeX macros, layered over mesearch-markdown's base table
// (`\bbR`, `\calF`, `\bfx`, `\rmd`, `\defeq`, and the same pattern for every
// letter and Greek letter). A page adds its own in its frontmatter:
//
//     ---
//     katex_macros:
//         '\PP': '\mathbb{P}'
//     ---
//
// The course pages are written in standard LaTeX so that GitHub renders them
// too; these macros only render on the site.
export default {
    macros: {} as Record<string, string>,
};
