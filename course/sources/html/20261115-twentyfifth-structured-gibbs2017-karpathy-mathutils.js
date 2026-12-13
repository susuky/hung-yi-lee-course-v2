function zeros(rows, cols) {
	var M = new array(rows);
	for(var i=0;i<rows;i++) {
		var c = new Array(cols);
		for(var j=0;j<cols;j++) c[j]=0;
		M[i] = c;
	}
	return M;
}

function rand(rows, cols) {
	var M = new Array(rows);
	for(var i=0;i<rows;i++) {
		var c = new Array(cols);
		for(var j=0;j<cols;j++) c[j]=randf(0,1);
		M[i] = c;
	}
	return M;
}

function randf(a, b) {
	return Math.random()*(b-a)+a;
}

function randi(a, b) {
	return Math.floor(Math.random()*(b-a)+a);
}