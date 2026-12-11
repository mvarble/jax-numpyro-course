// The modules @mvarble/mesearch-cms serves to the site: the bound queries over
// the course's snapshot, and a loader for each page's compiled component.
declare module '$cms' {
    export const cms: import('$lib/cms/runtime').CourseCms;
}

declare module '$cms/loaders' {
    const loaders: Record<string, () => Promise<{ default: import('svelte').Component }>>;
    export default loaders;
}
