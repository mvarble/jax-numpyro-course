// A page's `#` heading is its title, which the article header already shows,
// so the body drops it. It runs after the cms has read the headings, so the
// table of contents and the anchors are unaffected.
export function remarkDropTitle() {
    return (tree: { children: Array<{ type: string; depth?: number }> }) => {
        const index = tree.children.findIndex((node) => node.type == 'heading');
        if (index >= 0 && tree.children[index]!.depth == 1) tree.children.splice(index, 1);
    };
}
