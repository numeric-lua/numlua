--
-- Array-like inputs for nanquantile/nanpercentile/iqr/cov/corrcoef.
--

local numlua = require("numlua")

test("nanquantile accepts a table", function()
  assert_near(numlua.nanquantile({ 1, 0 / 0, 3 }, 0.5):item(), 2, 1e-6)
end)

test("nanpercentile accepts a table", function()
  assert_near(numlua.nanpercentile({ 1, 0 / 0, 3 }, 50):item(), 2, 1e-6)
end)

test("iqr accepts a table", function()
  assert_near(numlua.iqr({ 1, 2, 3, 4 }):item(), 1.5, 1e-6)
end)

test("cov accepts a table", function()
  local value = numlua.cov({ 1, 2, 3 })
  assert_near(value:item(), 1, 1e-6)
end)

test("corrcoef accepts a table", function()
  local value = numlua.corrcoef({ 1, 2, 3 })
  assert_near(value:item(), 1, 1e-6)
end)
