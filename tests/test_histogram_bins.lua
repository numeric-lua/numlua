--
-- String bin estimators for histograms.
--

local numlua = require("numlua")

test("auto bin estimator produces usable edges", function()
  local values = numlua.array({ 1, 2, 3, 4 }, { dtype = "float64" })
  local counts, edges = numlua.histogram(values, { bins = "auto" })
  assert_eq(edges:numel(), 4)
  assert_eq(counts:sum():item(), 4)
end)

test("fd estimator responds to IQR", function()
  local values = numlua.array({ 1, 2, 3, 4 }, { dtype = "float64" })
  local edges = numlua.histogram_bin_edges(values, { bins = "fd" })
  assert_eq(edges:numel(), 3)
  assert_true(edges:get(1) < edges:get(2))
end)

test("sturges estimator follows log2(n)+1", function()
  local values = numlua.arange(1, 9)
  local edges = numlua.histogram_bin_edges(values, { bins = "sturges" })
  assert_eq(edges:numel(), 5)
end)

test("scott estimator produces finite edges", function()
  local values = numlua.array({ 1, 2, 3, 4 }, { dtype = "float64" })
  local edges = numlua.histogram_bin_edges(values, { bins = "scott" })
  assert_eq(edges:numel(), 3)
  assert_true(edges:get(1) == edges:get(1))
end)

test("rice/sqrt estimators and validation", function()
  local values = numlua.arange(1, 9)
  assert_eq(numlua.histogram_bin_edges(values,
    { bins = "rice" }):numel(), 5)
  assert_eq(numlua.histogram_bin_edges(numlua.arange(1, 10),
    { bins = "sqrt" }):numel(), 4)
  assert_error(function()
    numlua.histogram_bin_edges(values, { bins = "nope" })
  end, "unsupported")
end)
