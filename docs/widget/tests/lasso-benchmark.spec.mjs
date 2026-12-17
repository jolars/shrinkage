import { expect, test } from "@playwright/test";

test.skip(
  !process.env.SHRINKAGE_DOCS_SITE,
  "Requires the generated benchmark page.",
);

test("renders four stacked convergence plots in the site theme", async ({
  page,
}) => {
  await page.emulateMedia({ colorScheme: "light" });
  await page.goto("/packages/python/benchmarks.html");
  const datasets = ["BRCA1", "Koussounadis2014", "AqSolDB", "Rhee2006"];
  for (const dataset of datasets) {
    await page
      .getByRole("heading", { name: dataset, exact: true })
      .scrollIntoViewIfNeeded();
    await expect(
      page.locator(`svg[aria-label="Lasso convergence on ${dataset}"]`),
    ).toBeVisible();
  }
  const figures = page.locator("figure.lasso-convergence");
  await expect(figures).toHaveCount(4);
  await expect(figures.first().locator("figcaption")).toContainText("5 of 5");
  const bounds = await figures.evaluateAll((elements) =>
    elements.map((figure) => figure.getBoundingClientRect().toJSON()),
  );
  for (let index = 1; index < bounds.length; index += 1) {
    expect(bounds[index].top).toBeGreaterThanOrEqual(bounds[index - 1].bottom);
  }
  expect(
    bounds.every(
      ({ left, right }) => left >= 0 && right <= page.viewportSize().width,
    ),
  ).toBe(true);

  const dot = figures.first().locator('[aria-label="dot"] path').first();
  await expect(dot).toHaveCSS("fill", "rgb(23, 102, 148)");
  await page
    .locator("[data-theme-toggle]")
    .first()
    .evaluate((toggle) => toggle.click());
  await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
  await expect(dot).toHaveCSS("fill", "rgb(142, 203, 255)");
});

test("renders two clustered lasso plots per loss with their solvers", async ({
  page,
}) => {
  await page.goto("/packages/python/clustered-lasso-benchmark.html");
  const datasets = {
    AqSolDB: ["PyLops", "OSQP"],
    "CT Slice Localization": ["PyLops", "OSQP"],
    "Adult (a9a)": ["Clarabel"],
    "IJCNN 2001 Challenge": ["Clarabel"],
  };
  for (const [dataset, methods] of Object.entries(datasets)) {
    await page
      .getByRole("heading", { name: dataset, exact: true })
      .scrollIntoViewIfNeeded();
    const plot = page.getByLabel(`Clustered lasso convergence on ${dataset}`, {
      exact: true,
    });
    await plot.scrollIntoViewIfNeeded();
    await expect(plot).toBeVisible();
    const figure = plot.locator("..");
    for (const method of ["shrinkage", ...methods]) {
      await expect(figure.getByText(new RegExp(`^${method} `))).toBeVisible();
    }
  }
  await expect(page.locator("figure.lasso-convergence")).toHaveCount(4);
});
