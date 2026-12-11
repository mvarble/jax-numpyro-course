<script lang="ts">
    import '@mvarble/mesearch-ui/fonts';
    import 'katex/dist/katex.min.css';
    import '@mvarble/mesearch-markdown/styles/katex.css';
    import '@mvarble/mesearch-ui/styles/index.css';
    import '../styles/course.css';

    import { goto, invalidateAll } from '$app/navigation';
    import { base } from '$app/paths';
    import { Shell, configure } from '@mvarble/mesearch-ui';
    import Logo from '$lib/Logo.svelte';

    let { children } = $props();

    configure({ lang: 'en', kinds: { unit: 'Unit', map: 'Concept map' } });

    // While the dev server runs, an edit to a page refreshes it in place.
    if (import.meta.hot) {
        import.meta.hot.on('mesearch-cms:update', () => void invalidateAll());
    }
</script>

<Shell
    title="JAX and NumPyro"
    home="{base}/"
    links={[
        { url: `${base}/`, label: 'Units', icon: 'book' },
        { url: `${base}/concept-map/`, label: 'Concept map', icon: 'list' },
    ]}
    search="{base}/search.json"
    navigate={goto}
>
    {#snippet logo()}<Logo />{/snippet}
    {@render children()}
</Shell>
