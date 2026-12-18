--
-- genfromtxt compatibility options usemask/loose/case_sensitive/etc.
--

local numlua = require("numlua")

local function with_text(content, callback)
  local path = os.tmpname()
  local handle = assert(io.open(path, "wb"))
  handle:write(content)
  handle:close()
  local ok, err = pcall(callback, path)
  os.remove(path)
  if not ok then error(err, 0) end
end

test("genfromtxt accepts usemask=false and rejects true", function()
  with_text("1 2\n3 4\n", function(path)
    local value = numlua.genfromtxt(path, { usemask = false })
    assert_tensor(value, { { 1, 2 }, { 3, 4 } })
    assert_error(function()
      numlua.genfromtxt(path, { usemask = true })
    end, "masked-array")
  end)
end)

test("genfromtxt loose=true uses filling values", function()
  with_text("1 x\n2 3\n", function(path)
    assert_error(function() numlua.genfromtxt(path) end, "invalid number")
    local value = numlua.genfromtxt(path, {
      loose = true, missing_values = "x", filling_values = { 0, 9 },
    })
    assert_tensor(value, { { 1, 9 }, { 2, 3 } })
  end)
end)

test("genfromtxt case_sensitive=false uppercases names", function()
  with_text("alpha beta\n1 2\n", function(path)
    local result = numlua.genfromtxt(path, {
      names = true, case_sensitive = false,
    })
    assert_tensor(result.ALPHA, { 1 })
    assert_tensor(result.BETA, { 2 })
  end)
end)

test("genfromtxt excludelist appends underscores", function()
  with_text("file value\n1 2\n", function(path)
    local result = numlua.genfromtxt(path, {
      names = true, excludelist = { "file" },
    })
    assert_tensor(result.file_, { 1 })
    assert_tensor(result.value, { 2 })
  end)
end)

test("genfromtxt defaultfmt is validated", function()
  with_text("1 2\n", function(path)
    assert_tensor(numlua.genfromtxt(path, { defaultfmt = "f%02i" }),
      { 1, 2 })
    assert_error(function()
      numlua.genfromtxt(path, { defaultfmt = 12 })
    end, "defaultfmt")
  end)
end)
