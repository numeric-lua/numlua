--
-- Array-like inputs for nan variance/cumulative/median helpers.
--

local numlua = require("numlua")

local values = { 1, 0 / 0, 3 }

test("nanvar accepts a table", function()
  assert_near(numlua.nanvar(values):item(), 1, 1e-6)
end)

test("nanstd accepts a table", function()
  assert_near(numlua.nanstd(values):item(), 1, 1e-6)
end)

test("nancumsum accepts a table", function()
  assert_tensor(numlua.nancumsum({ 1, 0 / 0, 3 }), { 1, 1, 4 })
end)

test("nancumprod accepts a table", function()
  assert_tensor(numlua.nancumprod({ 2, 0 / 0, 3 }), { 2, 2, 6 })
end)

test("nanmedian accepts a table", function()
  assert_near(numlua.nanmedian(values):item(), 2, 1e-6)
end)
