--
-- Array-like inputs for nan reductions.
--

local numlua = require("numlua")

local values = { 1, 0 / 0, 3 }

test("nansum accepts a table", function()
  assert_eq(numlua.nansum(values):item(), 4)
end)

test("nanprod accepts a table", function()
  assert_eq(numlua.nanprod(values):item(), 3)
end)

test("nanmean accepts a table", function()
  assert_near(numlua.nanmean(values):item(), 2, 1e-6)
end)

test("nanmin accepts a table", function()
  assert_eq(numlua.nanmin(values):item(), 1)
end)

test("nanmax accepts a table", function()
  assert_eq(numlua.nanmax(values):item(), 3)
end)
