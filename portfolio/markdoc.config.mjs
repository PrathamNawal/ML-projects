import { defineMarkdocConfig, component } from '@astrojs/markdoc/config';
import starlightMarkdoc from '@astrojs/starlight-markdoc';

// Custom tags. Markdoc fails the build on an unknown tag or a bad attribute.
export default defineMarkdocConfig({
  extends: [starlightMarkdoc()],
  tags: {
    errorchart: { render: component('./src/components/ErrorChart.astro') },
    diagram: {
      render: component('./src/components/Diagram.astro'),
      attributes: { name: { type: String, required: true, matches: ['release', 'loop'] } },
    },
    transcript: { render: component('./src/components/Transcript.astro') },
    demo: { render: component('./src/components/Demo.astro') },
  },
});
