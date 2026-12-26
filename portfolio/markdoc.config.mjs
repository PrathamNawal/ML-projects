import { defineMarkdocConfig, component } from '@astrojs/markdoc/config';
import starlightMarkdoc from '@astrojs/starlight-markdoc';

const named = { name: { type: String, required: true } };

// Custom tags. Markdoc fails the build on an unknown tag or a bad attribute.
export default defineMarkdocConfig({
  extends: [starlightMarkdoc()],
  tags: {
    views: {
      render: component('./src/components/Views.astro'),
      attributes: { project: { type: String, required: true }, active: { type: String, required: true, matches: ['story', 'design'] } },
    },
    architecture: { render: component('./src/components/Architecture.astro'), attributes: named },
    errorchart: { render: component('./src/components/ErrorChart.astro') },
    demo: { render: component('./src/components/Demo.astro') },
    transcript: { render: component('./src/components/Transcript.astro'), attributes: named },
  },
});
