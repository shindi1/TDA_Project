clean_logs:
	rm -f logs/*.log

clean_data:
	rm -rf data/mnist/pruned/ data/cifar10/pruned/ data/ag_news/pruned/

clean: clean_logs clean_data
