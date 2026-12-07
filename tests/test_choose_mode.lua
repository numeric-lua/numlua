--
-- choose wrap/clip modes.
--

local numlua = require("numlua")

local choices = { 10, 40 }

test("choose wrap wraps index values", function()
  local indices = numlua.array({ -1, 3 }, { dtype = "int64" })
  assert_tensor(numlua.choose(indices, choices, "wrap"), { 40, 40 })
end)

test("choose clip clamps index values", function()
  local indices = numlua.array({ -1, 3 }, { dtype = "int64" })
  assert_tensor(numlua.choose(indices, choices, "clip"), { 10, 40 })
end)

test("choose default mode raises", function()
  assert_error(function()
    numlua.choose(numlua.array({ 2 }, { dtype = "int64" }), choices)
  end, "out of range")
end)

test("choose wrap preserves valid indices", function()
  local indices = numlua.array({ 0, 1 }, { dtype = "int64" })
  assert_tensor(numlua.choose(indices, choices, "wrap"), { 10, 40 })
end)

test("choose validates mode", function()
  assert_error(function()
    numlua.choose(numlua.array({ 0 }, { dtype = "int64" }), choices, "bad")
  end, "mode")
end)
