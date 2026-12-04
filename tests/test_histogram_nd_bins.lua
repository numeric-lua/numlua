--
-- String bin estimators in histogram2d/histogramdd.
--

local numlua = require("numlua")

test("histogram2d supports shared string bins", function()
  local x = numlua.arange(1, 10)
  local y = numlua.arange(1, 10)
  local counts, xedges, yedges = numlua.histogram2d(x, y, { bins = "auto" })
  assert_eq(counts:size(1), xedges:numel() - 1)
  assert_eq(counts:size(2), yedges:numel() - 1)
  assert_eq(counts:sum():item(), 8)
end)

test("histogram2d supports per-axis string bins", function()
  local x = numlua.arange(1, 10)
  local y = numlua.arange(1, 10)
  local counts, xedges, yedges = numlua.histogram2d(x, y, {
    bins = { "sturges", "sqrt" },
  })
  assert_eq(xedges:numel(), 6)
  assert_eq(yedges:numel(), 4)
  assert_shape(counts, { 5, 3 })
end)

test("histogramdd supports shared string bins", function()
  local samples = numlua.array({
    { 1, 2 }, { 2, 3 }, { 3, 4 }, { 4, 5 }, { 5, 6 },
  }, { dtype = "float64" })
  local counts, edges = numlua.histogramdd(samples, { bins = "auto" })
  assert_eq(#edges, 2)
  assert_eq(counts:sum():item(), 4)
end)

test("histogramdd supports per-axis string bins", function()
  local samples = numlua.array({
    { 1, 2 }, { 2, 3 }, { 3, 4 }, { 4, 5 }, { 5, 6 },
  }, { dtype = "float64" })
  local counts, edges = numlua.histogramdd(samples, {
    bins = { "sturges", "sqrt" },
  })
  assert_eq(edges[1]:numel(), 5)
  assert_eq(edges[2]:numel(), 4)
  assert_shape(counts, { 4, 3 })
end)

test("histogram bins accept mixed estimators and integers", function()
  local x = numlua.arange(1, 10)
  local y = numlua.arange(1, 10)
  local counts, xedges, yedges = numlua.histogram2d(x, y, {
    bins = { 2, "sqrt" },
  })
  assert_eq(xedges:numel(), 3)
  assert_eq(yedges:numel(), 4)
  assert_shape(counts, { 2, 3 })
  assert_error(function()
    numlua.histogram2d(x, y, { bins = "nope" })
  end, "unsupported")
end)
