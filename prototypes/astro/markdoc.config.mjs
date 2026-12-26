import { defineMarkdocConfig, component } from '@astrojs/markdoc/config';
import starlightMarkdoc from '@astrojs/starlight-markdoc';

// Custom tags. Markdoc fails the build on an unknown tag or a bad attribute.
export default defineMarkdocConfig({
  extends: [starlightMarkdoc()],
  tags: {
    breakout: { render: component('./src/components/Breakout.astro') },
    errorchart: { render: component('./src/components/ErrorChart.astro') },
    pipeline: { render: component('./src/components/Pipeline.astro') },
    demo: { render: component('./src/components/Demo.astro') },
  },
});
